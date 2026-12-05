"""Official CWRU Bearing Dataset MATLAB loader, resampling, and windowing pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

CWRU_TARGET_SAMPLE_RATE_HZ = 12_000
CWRU_NORMAL_SAMPLE_RATE_HZ = 48_000
CWRU_FAULT_SAMPLE_RATE_HZ = 12_000
CWRU_WINDOW_SIZE = 4096


@dataclass(frozen=True)
class CWRUFileSpec:
    """Authoritative metadata specification for one official CWRU MAT recording."""

    filename: str
    file_id: str
    condition: str
    motor_load_hp: int
    original_sample_rate_hz: int
    defect_diameter_inches: str = "N/A"
    outer_race_position: str = "N/A"


CWRU_FILE_METADATA: dict[str, CWRUFileSpec] = {
    "97.mat": CWRUFileSpec("97.mat", "097", "NORMAL", 0, CWRU_NORMAL_SAMPLE_RATE_HZ),
    "98.mat": CWRUFileSpec("98.mat", "098", "NORMAL", 1, CWRU_NORMAL_SAMPLE_RATE_HZ),
    "99.mat": CWRUFileSpec("99.mat", "099", "NORMAL", 2, CWRU_NORMAL_SAMPLE_RATE_HZ),
    "100.mat": CWRUFileSpec("100.mat", "100", "NORMAL", 3, CWRU_NORMAL_SAMPLE_RATE_HZ),
    "105.mat": CWRUFileSpec("105.mat", "105", "INNER_RACE", 0, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "106.mat": CWRUFileSpec("106.mat", "106", "INNER_RACE", 1, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "107.mat": CWRUFileSpec("107.mat", "107", "INNER_RACE", 2, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "108.mat": CWRUFileSpec("108.mat", "108", "INNER_RACE", 3, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "118.mat": CWRUFileSpec("118.mat", "118", "BALL", 0, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "119.mat": CWRUFileSpec("119.mat", "119", "BALL", 1, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "120.mat": CWRUFileSpec("120.mat", "120", "BALL", 2, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "121.mat": CWRUFileSpec("121.mat", "121", "BALL", 3, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007"),
    "130.mat": CWRUFileSpec("130.mat", "130", "OUTER_RACE", 0, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007", "6"),
    "131.mat": CWRUFileSpec("131.mat", "131", "OUTER_RACE", 1, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007", "6"),
    "132.mat": CWRUFileSpec("132.mat", "132", "OUTER_RACE", 2, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007", "6"),
    "133.mat": CWRUFileSpec("133.mat", "133", "OUTER_RACE", 3, CWRU_FAULT_SAMPLE_RATE_HZ, "0.007", "6"),
}

CWRU_EXPECTED_FILES: tuple[str, ...] = tuple(CWRU_FILE_METADATA.keys())


class DuplicateSignalError(ValueError):
    """Raised when duplicate signal payloads or variables are detected across recordings."""


@dataclass(frozen=True)
class CWRURecording:
    """Loaded CWRU recording preserving original signals, 12 kHz resampled signals, and metadata."""

    bearing_id: str
    source_filename: str
    condition: str
    motor_load_hp: int
    rpm: int | None
    original_sample_rate_hz: int
    target_sample_rate_hz: int
    resampled: bool
    resampling_method: str
    selected_de_variable: str
    selected_fe_variable: str | None
    selected_ba_variable: str | None
    ignored_variables: tuple[str, ...]
    de_signal_raw: np.ndarray
    fe_signal_raw: np.ndarray | None
    ba_signal_raw: np.ndarray | None
    de_signal_12khz: np.ndarray
    fe_signal_12khz: np.ndarray | None
    ba_signal_12khz: np.ndarray | None
    de_signal_sha256: str


@dataclass(frozen=True)
class CWRUWindow:
    """A fixed-length 12 kHz vibration window tagged with recording provenance."""

    bearing_id: str
    source_filename: str
    source_variable: str
    condition: str
    motor_load_hp: int
    rpm: int | None
    original_sample_rate_hz: int
    sample_rate_hz: int
    window_index: int
    samples: np.ndarray


def _signal_sha256(signal: np.ndarray) -> str:
    arr = np.ascontiguousarray(signal, dtype=np.float64)
    return hashlib.sha256(arr.tobytes()).hexdigest().lower()


def _validate_signal_array(arr: np.ndarray, name: str) -> np.ndarray:
    vec = np.asarray(arr, dtype=np.float64).reshape(-1)
    if vec.size == 0:
        raise ValueError(f"Signal {name} is empty")
    if not np.isfinite(vec).all():
        raise ValueError(f"Signal {name} contains NaN or non-finite values")
    return vec


def resample_vibration_signal(
    signal: np.ndarray,
    original_fs_hz: int,
    target_fs_hz: int = CWRU_TARGET_SAMPLE_RATE_HZ,
) -> tuple[np.ndarray, bool, str]:
    """Validate sampling rate and anti-alias downsample 48 kHz signals to 12 kHz.

    Preserves the input signal untouched (returns a copy when no resampling is needed).
    Uses ``scipy.signal.resample_poly`` with Kaiser-windowed FIR anti-aliasing
    when downsampling (e.g. ``up=1, down=4`` for 48 kHz -> 12 kHz).
    """
    if original_fs_hz <= 0 or target_fs_hz <= 0:
        raise ValueError(
            f"Sampling rates must be positive, got original={original_fs_hz}, target={target_fs_hz}"
        )
    vec = _validate_signal_array(signal, "vibration_signal")

    if original_fs_hz == target_fs_hz:
        return vec.copy(), False, "none"

    if original_fs_hz < target_fs_hz:
        raise ValueError(
            f"Upsampling from {original_fs_hz} Hz to {target_fs_hz} Hz is not supported"
        )

    gcd = int(np.gcd(original_fs_hz, target_fs_hz))
    up = target_fs_hz // gcd
    down = original_fs_hz // gcd
    # resample_poly applies a zero-phase Kaiser-windowed FIR anti-alias filter before decimation
    resampled = np.asarray(resample_poly(vec, up=up, down=down), dtype=np.float64)
    if not np.isfinite(resampled).all():
        raise ValueError("Resampled signal contains non-finite values")
    return resampled, True, f"scipy.signal.resample_poly(up={up}, down={down})"


def load_cwru_recording(
    mat_path: Path | str,
    target_fs_hz: int = CWRU_TARGET_SAMPLE_RATE_HZ,
) -> CWRURecording:
    """Load one official CWRU .mat file using strict file-ID-based variable selection."""
    path = Path(mat_path)
    if not path.is_file():
        raise FileNotFoundError(f"CWRU MAT file not found: {path}")

    spec = CWRU_FILE_METADATA.get(path.name)
    if spec is None:
        raise ValueError(
            f"Unexpected CWRU filename {path.name!r}; expected one of {CWRU_EXPECTED_FILES}"
        )

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    all_user_keys = sorted(k for k in mat.keys() if not k.startswith("__"))

    expected_de = f"X{spec.file_id}_DE_time"
    expected_fe = f"X{spec.file_id}_FE_time"
    expected_ba = f"X{spec.file_id}_BA_time"
    expected_rpm = f"X{spec.file_id}RPM"

    if expected_de not in mat:
        raise KeyError(
            f"Expected Drive-End variable {expected_de!r} missing from {path.name}; "
            f"available keys={all_user_keys}"
        )

    de_raw = _validate_signal_array(mat[expected_de], expected_de)
    fe_raw = _validate_signal_array(mat[expected_fe], expected_fe) if expected_fe in mat else None
    ba_raw = _validate_signal_array(mat[expected_ba], expected_ba) if expected_ba in mat else None

    if expected_rpm in mat:
        rpm_arr = np.asarray(mat[expected_rpm]).reshape(-1)
        rpm_val: int | None = int(rpm_arr[0]) if rpm_arr.size >= 1 else None
    else:
        # Preserve missing RPM as None (98.mat and 99.mat do not embed RPM)
        rpm_val = None

    selected_keys = {expected_de}
    if fe_raw is not None:
        selected_keys.add(expected_fe)
    if ba_raw is not None:
        selected_keys.add(expected_ba)
    if expected_rpm in mat:
        selected_keys.add(expected_rpm)
    ignored = tuple(k for k in all_user_keys if k not in selected_keys)

    de_12k, was_resampled, method = resample_vibration_signal(
        de_raw,
        original_fs_hz=spec.original_sample_rate_hz,
        target_fs_hz=target_fs_hz,
    )
    fe_12k = (
        resample_vibration_signal(fe_raw, spec.original_sample_rate_hz, target_fs_hz)[0]
        if fe_raw is not None
        else None
    )
    ba_12k = (
        resample_vibration_signal(ba_raw, spec.original_sample_rate_hz, target_fs_hz)[0]
        if ba_raw is not None
        else None
    )

    return CWRURecording(
        bearing_id=f"cwru_{spec.file_id}",
        source_filename=spec.filename,
        condition=spec.condition,
        motor_load_hp=spec.motor_load_hp,
        rpm=rpm_val,
        original_sample_rate_hz=spec.original_sample_rate_hz,
        target_sample_rate_hz=target_fs_hz,
        resampled=was_resampled,
        resampling_method=method,
        selected_de_variable=expected_de,
        selected_fe_variable=expected_fe if fe_raw is not None else None,
        selected_ba_variable=expected_ba if ba_raw is not None else None,
        ignored_variables=ignored,
        de_signal_raw=de_raw,
        fe_signal_raw=fe_raw,
        ba_signal_raw=ba_raw,
        de_signal_12khz=de_12k,
        fe_signal_12khz=fe_12k,
        ba_signal_12khz=ba_12k,
        de_signal_sha256=_signal_sha256(de_raw),
    )


def load_cwru_dataset(
    data_dir: Path | str,
    filenames: Sequence[str] = CWRU_EXPECTED_FILES,
    target_fs_hz: int = CWRU_TARGET_SAMPLE_RATE_HZ,
) -> list[CWRURecording]:
    """Load all expected CWRU MAT recordings and reject duplicate signal arrays."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"CWRU data directory not found: {root}")

    recordings: list[CWRURecording] = []
    seen_vars: dict[str, str] = {}
    seen_hashes: dict[str, str] = {}

    for filename in filenames:
        rec = load_cwru_recording(root / filename, target_fs_hz=target_fs_hz)
        if rec.selected_de_variable in seen_vars:
            raise DuplicateSignalError(
                f"Duplicate DE variable {rec.selected_de_variable!r} across "
                f"{seen_vars[rec.selected_de_variable]} and {rec.source_filename}"
            )
        if rec.de_signal_sha256 in seen_hashes:
            raise DuplicateSignalError(
                f"Duplicate DE signal payload across "
                f"{seen_hashes[rec.de_signal_sha256]} and {rec.source_filename}"
            )
        seen_vars[rec.selected_de_variable] = rec.source_filename
        seen_hashes[rec.de_signal_sha256] = rec.source_filename
        recordings.append(rec)

    return recordings


def segment_cwru_windows(
    recordings: Iterable[CWRURecording] | CWRURecording,
    window_size: int = CWRU_WINDOW_SIZE,
    step_size: int = CWRU_WINDOW_SIZE,
    channel: str = "DE",
) -> list[CWRUWindow]:
    """Segment 12 kHz CWRU signals into non-overlapping 4096-sample windows."""
    if window_size < 1 or step_size < 1:
        raise ValueError("window_size and step_size must be positive integers")

    channel_key = channel.strip().upper()
    if channel_key not in ("DE", "FE", "BA"):
        raise ValueError(f"channel must be 'DE', 'FE', or 'BA', got {channel!r}")

    rec_list = [recordings] if isinstance(recordings, CWRURecording) else list(recordings)
    windows: list[CWRUWindow] = []

    for rec in rec_list:
        if channel_key == "DE":
            signal = rec.de_signal_12khz
            var_name = rec.selected_de_variable
        elif channel_key == "FE":
            signal = rec.fe_signal_12khz
            var_name = rec.selected_fe_variable or ""
        else:
            signal = rec.ba_signal_12khz
            var_name = rec.selected_ba_variable or ""

        if signal is None:
            continue
        if signal.size < window_size:
            raise ValueError(
                f"Recording {rec.source_filename} ({channel_key}) has {signal.size} samples, "
                f"shorter than window_size={window_size}"
            )

        for win_idx, start in enumerate(range(0, signal.size - window_size + 1, step_size)):
            windows.append(
                CWRUWindow(
                    bearing_id=rec.bearing_id,
                    source_filename=rec.source_filename,
                    source_variable=var_name,
                    condition=rec.condition,
                    motor_load_hp=rec.motor_load_hp,
                    rpm=rec.rpm,
                    original_sample_rate_hz=rec.original_sample_rate_hz,
                    sample_rate_hz=rec.target_sample_rate_hz,
                    window_index=win_idx,
                    samples=signal[start : start + window_size].copy(),
                )
            )

    return windows


def assert_no_recording_leakage(
    *splits: Sequence[CWRUWindow],
) -> None:
    """Verify that no ``source_filename`` or ``bearing_id`` appears in more than one split."""
    seen_files: set[str] = set()
    seen_bearings: set[str] = set()
    for split_idx, split in enumerate(splits):
        split_files = {w.source_filename for w in split}
        split_bearings = {w.bearing_id for w in split}
        overlap_files = seen_files & split_files
        overlap_bearings = seen_bearings & split_bearings
        if overlap_files or overlap_bearings:
            raise ValueError(
                f"Recording-level leakage detected in split {split_idx}: "
                f"files={sorted(overlap_files)}, bearings={sorted(overlap_bearings)}"
            )
        seen_files.update(split_files)
        seen_bearings.update(split_bearings)
