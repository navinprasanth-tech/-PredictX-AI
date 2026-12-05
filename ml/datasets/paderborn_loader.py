"""Paderborn University Bearing DataCenter MATLAB loader and multi-rate window segmenter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from scipy.io import loadmat

PADERBORN_CHANNEL_NAMES: tuple[str, ...] = (
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
    "speed",
    "torque",
    "force",
    "temp_2_bearing_module",
)

PADERBORN_HOST_CHANNELS: tuple[str, ...] = (
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
)
PADERBORN_MECH_CHANNELS: tuple[str, ...] = ("speed", "torque", "force")
PADERBORN_TEMP_CHANNELS: tuple[str, ...] = ("temp_2_bearing_module",)

PADERBORN_NOMINAL_RATES_HZ: dict[str, int] = {
    "vibration_1": 64_000,
    "phase_current_1": 64_000,
    "phase_current_2": 64_000,
    "speed": 4_000,
    "torque": 4_000,
    "force": 4_000,
    "temp_2_bearing_module": 1,
}

# Documented physical units from Paderborn Kat-DataCenter (MAT Y.Unit fields are empty)
PADERBORN_DOCUMENTED_UNITS: dict[str, str] = {
    "vibration_1": "m/s^2",
    "phase_current_1": "A",
    "phase_current_2": "A",
    "speed": "rpm",
    "torque": "Nm",
    "force": "N",
    "temp_2_bearing_module": "degC",
}

PADERBORN_BEARING_CONDITIONS: dict[str, str] = {
    "K001": "NORMAL",
    "KA01": "OUTER_RACE",
    "KI01": "INNER_RACE",
}

_FILENAME_PATTERN = re.compile(r"^(N\d+_M\d+_F\d+)_(K[A-Z]?\d+)_(\d+)$")


@dataclass(frozen=True)
class PaderbornRecording:
    """Loaded Paderborn MAT recording with native multi-rate channels and provenance."""

    bearing_id: str
    recording_id: str
    source_filename: str
    source_path: str
    condition: str
    operating_condition: str
    run_index: int
    measurement_id: int | None
    recording_datetime: str | None
    nominal_sample_rates_hz: dict[str, int]
    effective_sample_rates_hz: dict[str, float]
    channel_units: dict[str, str]
    t_host: np.ndarray
    t_mech: np.ndarray
    t_temp: np.ndarray
    vibration_1: np.ndarray
    phase_current_1: np.ndarray
    phase_current_2: np.ndarray
    speed: np.ndarray
    torque: np.ndarray
    force: np.ndarray
    temp_2_bearing_module: np.ndarray


@dataclass(frozen=True)
class PaderbornWindow:
    """Time-synchronized multi-rate window keeping native per-raster sampling intact.

    Channels are aligned strictly by their native ``X`` time vectors within
    ``[t_start_s, t_end_s)`` without cross-rate interpolation or concatenation.
    """

    bearing_id: str
    recording_id: str
    source_filename: str
    condition: str
    operating_condition: str
    measurement_id: int | None
    window_index: int
    t_start_s: float
    t_end_s: float
    t_host: np.ndarray
    t_mech: np.ndarray
    t_temp: np.ndarray
    vibration_1: np.ndarray
    phase_current_1: np.ndarray
    phase_current_2: np.ndarray
    speed: np.ndarray
    torque: np.ndarray
    force: np.ndarray
    temp_2_bearing_module: np.ndarray
    recording_temp_slope_c_per_s: float


def _validate_vector(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"Channel {name!r} is empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"Channel {name!r} contains NaN or non-finite values")
    return arr


def _validate_time_axis(values: object, raster_name: str) -> np.ndarray:
    t = _validate_vector(values, f"X[{raster_name}]")
    if t.size >= 2 and np.any(np.diff(t) <= 0.0):
        raise ValueError(f"Time axis X[{raster_name}] is not strictly increasing")
    return t


def _estimate_rate_hz(t: np.ndarray) -> float:
    if t.size < 2:
        return 1.0
    dt = float(np.median(np.diff(t)))
    return float(1.0 / dt) if dt > 0.0 else 0.0


def parse_paderborn_filename(stem: str) -> tuple[str, str, int]:
    """Parse ``<OperatingCondition>_<BearingID>_<RunIndex>`` filename stem."""
    match = _FILENAME_PATTERN.match(stem)
    if not match:
        raise ValueError(f"Unexpected Paderborn MAT filename stem: {stem!r}")
    op_cond, bearing_id, run_str = match.groups()
    if bearing_id not in PADERBORN_BEARING_CONDITIONS:
        raise ValueError(
            f"Unsupported bearing_id {bearing_id!r}; expected one of {tuple(PADERBORN_BEARING_CONDITIONS)}"
        )
    return op_cond, bearing_id, int(run_str)


def load_paderborn_recording(mat_path: Path | str) -> PaderbornRecording:
    """Load one Paderborn MAT file preserving native multi-rate channels and metadata."""
    path = Path(mat_path)
    if not path.is_file():
        raise FileNotFoundError(f"Paderborn MAT file not found: {path}")

    op_cond, bearing_id, run_idx = parse_paderborn_filename(path.stem)
    condition = PADERBORN_BEARING_CONDITIONS[bearing_id]

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    user_keys = [k for k in mat.keys() if not k.startswith("__")]
    if path.stem in mat:
        top_key = path.stem
    elif len(user_keys) == 1:
        top_key = user_keys[0]
    else:
        raise KeyError(
            f"Cannot resolve top-level struct in {path.name}; available keys={user_keys}"
        )

    root_obj = mat[top_key]
    if not (hasattr(root_obj, "X") and hasattr(root_obj, "Y")):
        raise ValueError(f"MAT struct {top_key!r} in {path.name} missing 'X' or 'Y' arrays")

    xmap = {str(getattr(x, "Raster")): x for x in np.atleast_1d(root_obj.X)}
    for required_raster in ("HostService", "Mech_4kHz", "Temp_1Hz"):
        if required_raster not in xmap:
            raise KeyError(f"Missing time raster {required_raster!r} in {path.name}")

    t_host = _validate_time_axis(xmap["HostService"].Data, "HostService")
    t_mech = _validate_time_axis(xmap["Mech_4kHz"].Data, "Mech_4kHz")
    t_temp = _validate_time_axis(xmap["Temp_1Hz"].Data, "Temp_1Hz")

    ymap = {str(getattr(y, "Name")): y for y in np.atleast_1d(root_obj.Y)}
    for cname in PADERBORN_CHANNEL_NAMES:
        if cname not in ymap:
            raise KeyError(f"Missing required channel {cname!r} in {path.name}")

    channels = {cname: _validate_vector(ymap[cname].Data, cname) for cname in PADERBORN_CHANNEL_NAMES}

    for cname in PADERBORN_HOST_CHANNELS:
        if channels[cname].size != t_host.size:
            raise ValueError(
                f"{path.name}: {cname} len ({channels[cname].size}) != HostService len ({t_host.size})"
            )
    for cname in PADERBORN_MECH_CHANNELS:
        if channels[cname].size != t_mech.size:
            raise ValueError(
                f"{path.name}: {cname} len ({channels[cname].size}) != Mech_4kHz len ({t_mech.size})"
            )
    for cname in PADERBORN_TEMP_CHANNELS:
        if channels[cname].size != t_temp.size:
            raise ValueError(
                f"{path.name}: {cname} len ({channels[cname].size}) != Temp_1Hz len ({t_temp.size})"
            )

    meas_id: int | None = None
    if hasattr(root_obj, "Info") and hasattr(root_obj.Info, "MeasurementID"):
        meas_id = int(root_obj.Info.MeasurementID)

    rec_dt: str | None = None
    if (
        hasattr(root_obj, "Description")
        and hasattr(root_obj.Description, "General")
        and hasattr(root_obj.Description.General, "DateTime")
    ):
        rec_dt = str(root_obj.Description.General.DateTime)

    host_fs = _estimate_rate_hz(t_host)
    mech_fs = _estimate_rate_hz(t_mech)
    temp_fs = _estimate_rate_hz(t_temp)
    effective_rates = {
        "vibration_1": host_fs,
        "phase_current_1": host_fs,
        "phase_current_2": host_fs,
        "speed": mech_fs,
        "torque": mech_fs,
        "force": mech_fs,
        "temp_2_bearing_module": temp_fs,
    }

    return PaderbornRecording(
        bearing_id=bearing_id,
        recording_id=path.stem,
        source_filename=path.name,
        source_path=str(path),
        condition=condition,
        operating_condition=op_cond,
        run_index=run_idx,
        measurement_id=meas_id,
        recording_datetime=rec_dt,
        nominal_sample_rates_hz=dict(PADERBORN_NOMINAL_RATES_HZ),
        effective_sample_rates_hz=effective_rates,
        channel_units=dict(PADERBORN_DOCUMENTED_UNITS),
        t_host=t_host,
        t_mech=t_mech,
        t_temp=t_temp,
        vibration_1=channels["vibration_1"],
        phase_current_1=channels["phase_current_1"],
        phase_current_2=channels["phase_current_2"],
        speed=channels["speed"],
        torque=channels["torque"],
        force=channels["force"],
        temp_2_bearing_module=channels["temp_2_bearing_module"],
    )


def load_paderborn_dataset(
    extracted_dir: Path | str,
    bearings: Sequence[str] = tuple(PADERBORN_BEARING_CONDITIONS.keys()),
) -> list[PaderbornRecording]:
    """Load all Paderborn MAT recordings under ``extracted_dir`` for specified bearings."""
    root = Path(extracted_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Paderborn extracted directory not found: {root}")

    recordings: list[PaderbornRecording] = []
    seen_ids: set[str] = set()
    for bearing in bearings:
        bdir = root / bearing
        if not bdir.is_dir():
            raise FileNotFoundError(f"Expected bearing directory not found: {bdir}")
        for mat_path in sorted(bdir.glob("*.mat")):
            rec = load_paderborn_recording(mat_path)
            if rec.recording_id in seen_ids:
                raise ValueError(f"Duplicate recording_id detected: {rec.recording_id}")
            seen_ids.add(rec.recording_id)
            recordings.append(rec)
    return recordings


def segment_paderborn_windows(
    recordings: Iterable[PaderbornRecording] | PaderbornRecording,
    window_duration_s: float = 1.0,
    n_windows: int = 4,
) -> list[PaderbornWindow]:
    """Partition recordings into time-aligned multi-rate windows without interpolation.

    By default creates 4 non-overlapping 1.0-second windows over the ~4 s capture:
    window 0 captures ``t < 1.0`` (including ~-5 ms trigger lead), windows 1..2
    capture ``[k, k + 1.0)``, and window 3 captures ``t >= 3.0`` through end.
    """
    if window_duration_s <= 0.0 or n_windows < 1:
        raise ValueError("window_duration_s must be > 0 and n_windows >= 1")

    rec_list = [recordings] if isinstance(recordings, PaderbornRecording) else list(recordings)
    windows: list[PaderbornWindow] = []

    for rec in rec_list:
        if rec.t_temp.size >= 2:
            rec_temp_slope = float(np.polyfit(rec.t_temp, rec.temp_2_bearing_module, 1)[0])
        else:
            rec_temp_slope = 0.0

        for idx in range(n_windows):
            t_start = idx * window_duration_s
            t_end = (idx + 1) * window_duration_s

            if idx == 0:
                host_mask = rec.t_host < t_end
                mech_mask = rec.t_mech < t_end
                temp_mask = rec.t_temp < t_end
            elif idx == n_windows - 1:
                host_mask = rec.t_host >= t_start
                mech_mask = rec.t_mech >= t_start
                temp_mask = rec.t_temp >= t_start
            else:
                host_mask = (rec.t_host >= t_start) & (rec.t_host < t_end)
                mech_mask = (rec.t_mech >= t_start) & (rec.t_mech < t_end)
                temp_mask = (rec.t_temp >= t_start) & (rec.t_temp < t_end)

            if not (host_mask.any() and mech_mask.any() and temp_mask.any()):
                raise ValueError(
                    f"Empty raster slice in {rec.recording_id} window {idx} "
                    f"(host={host_mask.sum()}, mech={mech_mask.sum()}, temp={temp_mask.sum()})"
                )

            windows.append(
                PaderbornWindow(
                    bearing_id=rec.bearing_id,
                    recording_id=rec.recording_id,
                    source_filename=rec.source_filename,
                    condition=rec.condition,
                    operating_condition=rec.operating_condition,
                    measurement_id=rec.measurement_id,
                    window_index=idx,
                    t_start_s=float(t_start),
                    t_end_s=float(t_end),
                    t_host=rec.t_host[host_mask].copy(),
                    t_mech=rec.t_mech[mech_mask].copy(),
                    t_temp=rec.t_temp[temp_mask].copy(),
                    vibration_1=rec.vibration_1[host_mask].copy(),
                    phase_current_1=rec.phase_current_1[host_mask].copy(),
                    phase_current_2=rec.phase_current_2[host_mask].copy(),
                    speed=rec.speed[mech_mask].copy(),
                    torque=rec.torque[mech_mask].copy(),
                    force=rec.force[mech_mask].copy(),
                    temp_2_bearing_module=rec.temp_2_bearing_module[temp_mask].copy(),
                    recording_temp_slope_c_per_s=rec_temp_slope,
                )
            )

    return windows


def assert_no_paderborn_leakage(*splits: Sequence[PaderbornWindow]) -> None:
    """Verify no ``recording_id`` or ``source_filename`` overlaps across splits."""
    seen_rec_ids: set[str] = set()
    seen_files: set[str] = set()
    for split_idx, split in enumerate(splits):
        rec_ids = {w.recording_id for w in split}
        files = {w.source_filename for w in split}
        overlap_r = seen_rec_ids & rec_ids
        overlap_f = seen_files & files
        if overlap_r or overlap_f:
            raise ValueError(
                f"Recording-level leakage detected in split {split_idx}: "
                f"recordings={sorted(overlap_r)}, files={sorted(overlap_f)}"
            )
        seen_rec_ids.update(rec_ids)
        seen_files.update(files)
