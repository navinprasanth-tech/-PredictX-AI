"""Per-motor robust healthy baseline learning (median + MAD) and deviation normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ml.feature_extraction.motor_features import RF_FEATURE_NAMES, validate_eight_features

BASELINE_STATUS_CALIBRATING = "CALIBRATING"
BASELINE_STATUS_READY = "READY"

DEFAULT_MIN_CALIBRATION_SAMPLES = 20
MAD_CONSISTENCY_CONSTANT = 1.4826
IQR_CONSISTENCY_CONSTANT = 1.3489795
ZERO_SCALE_EPS = 1e-9

# Documented minimum scale floor per feature when calibration variance is zero/quantized.
MIN_FEATURE_SCALE: dict[str, float] = {
    "vib_rms": 0.02,
    "vib_mean": 0.02,
    "vib_std": 0.01,
    "current_rms": 0.005,
    "current_mean": 0.005,
    "current_std": 0.005,
    "rpm": 10.0,
    "temp_C": 0.5,
}


class BaselineContaminationError(ValueError):
    """Raised when abnormal, fault-labeled, or unhealthy data is fed to a healthy baseline."""


class BaselineNotReadyError(RuntimeError):
    """Raised when normalization is requested while a motor baseline is still CALIBRATING."""


def _validate_motor_id(motor_id: str) -> str:
    if not isinstance(motor_id, str) or not motor_id.strip() or motor_id != motor_id.strip():
        raise ValueError(
            f"motor_id must be a non-empty string without leading/trailing whitespace, got {motor_id!r}"
        )
    return motor_id


def _extract_validated_vector(sample: Any) -> np.ndarray:
    """Extract and validate an 8-feature vector without accepting label metadata."""
    if hasattr(sample, "model_input_features") and callable(sample.model_input_features):
        scenario_label = getattr(sample, "scenario_label", None)
        if scenario_label is not None and str(scenario_label).upper() != "NORMAL":
            raise BaselineContaminationError(
                f"Cannot use non-healthy scenario {scenario_label!r} for healthy baseline calibration"
            )
        ordered = validate_eight_features(sample.model_input_features())
    elif isinstance(sample, Mapping):
        for forbidden_key in ("scenario_label", "status", "label"):
            if forbidden_key in sample and str(sample[forbidden_key]).upper() != "NORMAL":
                raise BaselineContaminationError(
                    f"Cannot use labeled abnormal sample ({forbidden_key}={sample[forbidden_key]!r}) in baseline"
                )
        ordered = validate_eight_features(sample)
    else:
        ordered = validate_eight_features(sample)

    return np.array([ordered[name] for name in RF_FEATURE_NAMES], dtype=np.float64)


@dataclass(frozen=True)
class MotorBaselineStats:
    """Fitted robust healthy baseline statistics for the 8 core motor features."""

    motor_id: str
    feature_names: tuple[str, ...]
    median: np.ndarray
    mad: np.ndarray
    scale: np.ndarray
    scale_sources: tuple[str, ...]
    feature_min: np.ndarray
    feature_max: np.ndarray
    sample_count: int


@dataclass
class _MotorBaselineEntry:
    """Mutable calibration buffer and fitted baseline state for a single motor."""

    motor_id: str
    min_samples: int
    buffer: list[np.ndarray] = field(default_factory=list)
    stats: MotorBaselineStats | None = None

    @property
    def status(self) -> str:
        return BASELINE_STATUS_READY if self.stats is not None else BASELINE_STATUS_CALIBRATING


def _compute_robust_stats(motor_id: str, matrix: np.ndarray) -> MotorBaselineStats:
    medians = np.median(matrix, axis=0)
    mads = np.median(np.abs(matrix - medians), axis=0)
    q75 = np.percentile(matrix, 75.0, axis=0)
    q25 = np.percentile(matrix, 25.0, axis=0)
    iqrs = q75 - q25
    stds = np.std(matrix, axis=0, ddof=0)

    scales = np.empty(len(RF_FEATURE_NAMES), dtype=np.float64)
    sources: list[str] = []

    for idx, name in enumerate(RF_FEATURE_NAMES):
        floor = MIN_FEATURE_SCALE[name]
        mad_scaled = float(MAD_CONSISTENCY_CONSTANT * mads[idx])
        iqr_scaled = float(iqrs[idx] / IQR_CONSISTENCY_CONSTANT)
        std_val = float(stds[idx])

        if mad_scaled > ZERO_SCALE_EPS:
            raw_scale = mad_scaled
            src = "mad"
        elif iqr_scaled > ZERO_SCALE_EPS:
            raw_scale = iqr_scaled
            src = "iqr_fallback"
        elif std_val > ZERO_SCALE_EPS:
            raw_scale = std_val
            src = "std_fallback"
        else:
            raw_scale = floor
            src = "floor_fallback"

        if raw_scale < floor:
            scales[idx] = floor
            sources.append(f"{src}_floored" if src != "floor_fallback" else src)
        else:
            scales[idx] = raw_scale
            sources.append(src)

    return MotorBaselineStats(
        motor_id=motor_id,
        feature_names=RF_FEATURE_NAMES,
        median=medians,
        mad=mads,
        scale=scales,
        scale_sources=tuple(sources),
        feature_min=np.min(matrix, axis=0),
        feature_max=np.max(matrix, axis=0),
        sample_count=int(matrix.shape[0]),
    )


class MotorBaselineManager:
    """Maintains independent healthy baselines (median + MAD) for arbitrary registered motors."""

    def __init__(
        self,
        motor_ids: Iterable[str] = (),
        min_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES,
    ) -> None:
        if int(min_samples) < 3:
            raise ValueError(f"min_samples must be >= 3 for robust baseline estimation, got {min_samples}")
        self._min_samples = int(min_samples)
        self._entries: dict[str, _MotorBaselineEntry] = {}
        for mid in motor_ids:
            self.register_motor(mid)

    @property
    def min_samples(self) -> int:
        return self._min_samples

    @property
    def motor_ids(self) -> tuple[str, ...]:
        return tuple(self._entries.keys())

    def has_motor(self, motor_id: str) -> bool:
        return motor_id in self._entries

    def register_motor(self, motor_id: str, min_samples: int | None = None) -> None:
        """Register a new motor in CALIBRATING state."""
        validated = _validate_motor_id(motor_id)
        if validated in self._entries:
            raise ValueError(f"Motor {validated!r} is already registered in baseline manager")
        req = self._min_samples if min_samples is None else int(min_samples)
        if req < 3:
            raise ValueError(f"min_samples must be >= 3, got {req}")
        self._entries[validated] = _MotorBaselineEntry(motor_id=validated, min_samples=req)

    def remove_motor(self, motor_id: str) -> None:
        """Remove a motor and its baseline state."""
        if motor_id not in self._entries:
            raise KeyError(f"Unknown motor_id {motor_id!r}")
        self._entries.pop(motor_id)

    def _get_entry(self, motor_id: str) -> _MotorBaselineEntry:
        if motor_id not in self._entries:
            raise KeyError(
                f"Unknown motor_id {motor_id!r}; registered motors: {tuple(self._entries.keys())}"
            )
        return self._entries[motor_id]

    def get_status(self, motor_id: str) -> str:
        """Return 'CALIBRATING' or 'READY' for ``motor_id``."""
        return self._get_entry(motor_id).status

    def is_ready(self, motor_id: str) -> bool:
        """Return True only when ``motor_id`` has met its healthy sample requirement."""
        return self._get_entry(motor_id).status == BASELINE_STATUS_READY

    def sample_count(self, motor_id: str) -> int:
        """Return number of healthy calibration samples collected for ``motor_id``."""
        entry = self._get_entry(motor_id)
        return entry.stats.sample_count if entry.stats is not None else len(entry.buffer)

    def get_stats(self, motor_id: str) -> MotorBaselineStats | None:
        """Return fitted ``MotorBaselineStats`` or None if still CALIBRATING."""
        return self._get_entry(motor_id).stats

    def add_healthy_sample(
        self,
        motor_id: str,
        sample: Any,
        *,
        is_healthy: bool = True,
        detected_abnormal: bool = False,
        predicted_class: str | None = None,
    ) -> str:
        """Add an explicitly designated healthy sample to ``motor_id``'s calibration buffer.

        Rejects any sample flagged as unhealthy or abnormal so a healthy baseline is
        never silently polluted by detected faults or anomalies.
        """
        entry = self._get_entry(motor_id)
        if not is_healthy or detected_abnormal:
            raise BaselineContaminationError(
                f"Rejected abnormal/unhealthy sample from baseline update for {motor_id!r}"
            )
        if predicted_class is not None and predicted_class != "NORMAL":
            raise BaselineContaminationError(
                f"Rejected non-NORMAL prediction {predicted_class!r} from healthy baseline for {motor_id!r}"
            )

        vec = _extract_validated_vector(sample)
        entry.buffer.append(vec)
        if len(entry.buffer) >= entry.min_samples:
            matrix = np.vstack(entry.buffer)
            entry.stats = _compute_robust_stats(motor_id, matrix)
        return entry.status

    def fit_healthy_baseline(
        self,
        motor_id: str,
        samples: Sequence[Any],
        *,
        is_healthy_flags: Sequence[bool] | None = None,
        detected_abnormal_flags: Sequence[bool] | None = None,
    ) -> MotorBaselineStats:
        """Fit (or recalibrate) ``motor_id``'s healthy baseline from an explicit healthy batch."""
        entry = self._get_entry(motor_id)
        sample_list = list(samples)
        if is_healthy_flags is not None and len(is_healthy_flags) != len(sample_list):
            raise ValueError("is_healthy_flags length must match samples length")
        if detected_abnormal_flags is not None and len(detected_abnormal_flags) != len(sample_list):
            raise ValueError("detected_abnormal_flags length must match samples length")

        validated_rows: list[np.ndarray] = []
        for idx, sample in enumerate(sample_list):
            healthy_ok = True if is_healthy_flags is None else bool(is_healthy_flags[idx])
            abn_flag = False if detected_abnormal_flags is None else bool(detected_abnormal_flags[idx])
            if not healthy_ok or abn_flag:
                raise BaselineContaminationError(
                    f"Sample index {idx} for {motor_id!r} is marked abnormal/unhealthy; baseline fit aborted"
                )
            validated_rows.append(_extract_validated_vector(sample))

        if len(validated_rows) < entry.min_samples:
            raise ValueError(
                f"Insufficient healthy samples for {motor_id!r}: "
                f"got {len(validated_rows)}, require at least {entry.min_samples}"
            )

        matrix = np.vstack(validated_rows)
        entry.buffer = list(validated_rows)
        entry.stats = _compute_robust_stats(motor_id, matrix)
        return entry.stats

    def start_recalibration(self, motor_id: str) -> None:
        """Clear ``motor_id``'s baseline and return it to CALIBRATING state."""
        entry = self._get_entry(motor_id)
        entry.buffer.clear()
        entry.stats = None

    def recalibrate(
        self,
        motor_id: str,
        healthy_samples: Sequence[Any],
        *,
        is_healthy_flags: Sequence[bool] | None = None,
        detected_abnormal_flags: Sequence[bool] | None = None,
    ) -> MotorBaselineStats:
        """Reset and re-fit ``motor_id``'s healthy baseline using new verified healthy samples."""
        self.start_recalibration(motor_id)
        return self.fit_healthy_baseline(
            motor_id,
            healthy_samples,
            is_healthy_flags=is_healthy_flags,
            detected_abnormal_flags=detected_abnormal_flags,
        )

    def normalize(self, motor_id: str, sample: Any) -> np.ndarray:
        """Transform one 8-feature vector into baseline-normalized deviations ``(x - median) / scale``."""
        entry = self._get_entry(motor_id)
        if entry.stats is None:
            raise BaselineNotReadyError(
                f"Motor {motor_id!r} baseline is CALIBRATING "
                f"({len(entry.buffer)}/{entry.min_samples} healthy samples)"
            )
        ordered = validate_eight_features(
            sample.model_input_features()
            if hasattr(sample, "model_input_features") and callable(sample.model_input_features)
            else sample
        )
        vec = np.array([ordered[name] for name in RF_FEATURE_NAMES], dtype=np.float64)
        return (vec - entry.stats.median) / entry.stats.scale

    def normalize_batch(self, motor_id: str, samples: Sequence[Any]) -> np.ndarray:
        """Transform a batch of samples into baseline-normalized deviations of shape ``(N, 8)``."""
        if not samples:
            raise ValueError("samples must not be empty")
        return np.vstack([self.normalize(motor_id, s) for s in samples])
