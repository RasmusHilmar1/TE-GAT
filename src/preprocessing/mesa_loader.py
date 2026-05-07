from __future__ import annotations

import warnings
import xml.etree.ElementTree as ET
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

EPOCH_S: int = 30
DEFAULT_PSG_CHANNELS: tuple[str, ...] = ("SpO2", "HR")


@lru_cache(maxsize=8)
def _load_overlap_df(overlap_path: str) -> pd.DataFrame:
    """Load and normalise the actigraphy overlap CSV, cached per file path."""
    df = pd.read_csv(overlap_path)
    df.columns = df.columns.str.strip().str.lower()
    return df


def get_act_start_line(overlap_path: str | Path, mesaid: int) -> int:
    """Return the actigraphy start line number for *mesaid* from the overlap CSV."""
    df = _load_overlap_df(str(overlap_path))

    if "line" not in df.columns:
        raise ValueError(
            f"Expected a 'line' column in overlap file '{overlap_path}'. "
            f"Columns present: {df.columns.tolist()}"
        )
    if "mesaid" not in df.columns:
        raise ValueError(
            f"Expected a 'mesaid' column in overlap file '{overlap_path}'. "
            f"Columns present: {df.columns.tolist()}"
        )

    rows = df[df["mesaid"] == mesaid]
    if rows.empty:
        raise ValueError(
            f"mesaid={mesaid} not found in overlap file '{overlap_path}'. "
            f"Available IDs: {sorted(df['mesaid'].unique()[:10].tolist())} …"
        )
    return int(rows.iloc[0]["line"])


def load_mesa_subject(
    edf_path: str | Path,
    staging_path: str | Path,
    actigraphy_path: str | Path,
    act_start_line: int,
    target_hz: float = 4.0,
    psg_channels: tuple[str, ...] = DEFAULT_PSG_CHANNELS,
) -> pd.DataFrame:
    """Load one MESA subject into a time-indexed DataFrame.

    Reads the PSG EDF, sleep staging file, and Actiwatch CSV; resamples all
    PSG channels to *target_hz*; expands 30-second staging and actigraphy
    epochs to the same sample rate; and returns a single aligned DataFrame.

    Parameters
    ----------
    edf_path:
        Path to the subject's PSG EDF file.
    staging_path:
        Path to the sleep staging file (.xml Profusion/NSRR, or .csv).
    actigraphy_path:
        Path to the subject-level Actiwatch activity CSV.
    act_start_line:
        Row index (from the overlap file) at which this subject's PSG window
        begins in the Actiwatch CSV.  Obtain via :func:`get_act_start_line`.
    target_hz:
        Desired output sample rate in Hz (default 4 Hz).  4 Hz keeps the
        Nyquist limit at 2 Hz, which covers the respiratory waveform
        (0.2–0.5 Hz) and preserves flow-cessation signatures needed for
        apnea detection.  Using 1 Hz causes block-averaging to smooth away
        short apnea events in Flow/Thor/Abdo.
    psg_channels:
        EDF channel labels to extract.  Missing channels emit a warning.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex aligned to PSG recording start, one column per PSG
        channel plus ``sleep_stage`` (int8) and ``actigraphy`` (float64).
    """
    try:
        import pyedflib 
    except ImportError:
        raise ImportError(
            "pyedflib is required for loading MESA EDF files. "
            "Install it with: pip install pyedflib"
        )

    edf_path = Path(edf_path)
    staging_path = Path(staging_path)
    actigraphy_path = Path(actigraphy_path)

    signals, start_dt, duration_s = _read_psg_edf(edf_path, psg_channels, target_hz)
    n_samples = int(round(duration_s * target_hz))
    index = pd.date_range(
        start_dt,
        periods=n_samples,
        freq=pd.Timedelta(seconds=1.0 / target_hz),
    )

    staging_epochs = _read_staging(staging_path)
    staging_samples = _expand_epochs(staging_epochs, target_hz)
    signals["sleep_stage"] = _trim_or_pad(staging_samples, n_samples, fill_value=0.0)

    n_epochs_needed = int(np.ceil(duration_s / EPOCH_S))
    act_epochs = _read_actiwatch(actigraphy_path, act_start_line, n_epochs_needed)
    act_samples = _expand_epochs(act_epochs, target_hz)
    signals["actigraphy"] = _trim_or_pad(act_samples, n_samples, fill_value=np.nan)

    df = pd.DataFrame(signals, index=index)
    df["sleep_stage"] = df["sleep_stage"].astype(np.int8)
    return df


def _read_psg_edf(
    edf_path: Path,
    channels: tuple[str, ...],
    target_hz: float,
) -> tuple[dict[str, np.ndarray], datetime, float]:
    try:
        import pyedflib
    except ImportError:
        raise ImportError(
            "pyedflib is required for loading MESA EDF files. "
            "Install it with: pip install pyedflib"
        )

    f = pyedflib.EdfReader(str(edf_path))
    try:
        start_dt: datetime = f.getStartdatetime()
        duration_s: float = f.getFileDuration()
        labels: list[str] = [lbl.strip() for lbl in f.getSignalLabels()]
        exact_map: dict[str, int] = {lbl: i for i, lbl in enumerate(labels)}
        lower_map: dict[str, int] = {lbl.lower(): i for i, lbl in enumerate(labels)}

        if len(lower_map) < len(labels):
            warnings.warn(
                f"EDF file '{edf_path.name}' has channels whose names differ only by "
                f"case; case-insensitive fallback lookup may resolve to the wrong channel.",
                UserWarning,
                stacklevel=3,
            )

        signals: dict[str, np.ndarray] = {}
        for ch in channels:
            if ch in exact_map:
                idx = exact_map[ch]
            elif ch.lower() in lower_map:
                idx = lower_map[ch.lower()]
            else:
                warnings.warn(
                    f"Channel '{ch}' not found in {edf_path.name}. "
                    f"Available channels: {labels}",
                    UserWarning,
                    stacklevel=3,
                )
                continue

            raw = f.readSignal(idx)
            native_hz = float(f.getSampleFrequency(idx))
            signals[ch] = _resample(raw, native_hz, target_hz)
    finally:
        f.close()

    return signals, start_dt, duration_s


def _read_staging(staging_path: Path) -> np.ndarray:
    """Dispatch to the appropriate staging parser based on file extension."""
    suffix = staging_path.suffix.lower()
    if suffix == ".xml":
        return _parse_staging_xml(staging_path)
    if suffix in (".csv", ".tsv"):
        return _parse_staging_csv(staging_path)
    raise ValueError(
        f"Unsupported staging file format '{suffix}'. "
        f"Expected .xml (Profusion or NSRR) or .csv."
    )


_VALID_STAGE_CODES: frozenset[int] = frozenset({0, 1, 2, 3, 5})


def _validated_staging(arr: np.ndarray, source: str) -> np.ndarray:
    """Clip unexpected stage codes to [0, 5] and emit a warning if any are found."""
    unexpected = np.setdiff1d(arr, sorted(_VALID_STAGE_CODES))
    if len(unexpected) > 0:
        warnings.warn(
            f"Unexpected sleep stage codes {unexpected.tolist()} in '{source}'; "
            f"clipping to valid AASM range [0, 5].",
            UserWarning,
            stacklevel=4,
        )
        arr = np.clip(arr, 0, 5)
    return arr.astype(np.int8)


def _parse_staging_xml(path: Path) -> np.ndarray:
    try:
        tree = ET.parse(path)
    except ET.ParseError as exc:
        raise ValueError(
            f"Failed to parse staging XML '{path}': {exc}"
        ) from exc

    root = tree.getroot()

    stages_el = root.find(".//SleepStages")
    if stages_el is not None:
        raw = np.array(
            [int(el.text) for el in stages_el.findall("SleepStage")],
            dtype=int,
        )
        return _validated_staging(raw, path.name)

    scored_events = root.find(".//ScoredEvents")
    if scored_events is not None:
        events: list[tuple[float, int, int]] = []
        for ev in scored_events.findall("ScoredEvent"):
            concept = ev.findtext("EventConcept", "")
            etype = ev.findtext("EventType", "")
            # NSRR PSGAnnotation tags stages with EventType "Stages|Stages";
            # fall back to concept-keyword match for Profusion-style files that
            # omit EventType.
            if etype:
                if "stage" not in etype.lower():
                    continue
            else:
                concept_lc = concept.lower()
                if not any(kw in concept_lc for kw in ("stage", "wake", "rem")):
                    continue
            start_s = float(ev.findtext("Start", "0"))
            dur_s = float(ev.findtext("Duration", str(EPOCH_S)))
            n_epochs = max(1, int(round(dur_s / EPOCH_S)))
            code_str = concept.split("|")[-1].strip() if "|" in concept else concept.split()[-1]
            try:
                code = int(code_str)
            except ValueError:
                code = 5 if code_str.upper() == "R" else 0
            events.append((start_s, n_epochs, code))

        if events:
            events.sort(key=lambda x: x[0])
            total = sum(n for _, n, _ in events)
            raw = np.zeros(total, dtype=int)
            i = 0
            for _, n, code in events:
                raw[i: i + n] = code
                i += n
            return _validated_staging(raw, path.name)

    raise ValueError(
        f"Could not find sleep staging data in '{path}'. "
        f"Expected a Profusion XML (SleepStages) or NSRR events XML (ScoredEvents)."
    )


def _parse_staging_csv(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    col = next(
        (c for c in ("stage", "sleep_stage", "sleepstage", "scored_stage") if c in df.columns),
        None,
    )
    if col is None:
        raise ValueError(
            f"No sleep stage column found in '{path}'. "
            f"Columns present: {df.columns.tolist()}"
        )
    raw = df[col].to_numpy(dtype=int)
    return _validated_staging(raw, path.name)


def _read_actiwatch(
    csv_path: Path,
    start_line: int,
    n_epochs: int,
) -> np.ndarray:
    """Extract *n_epochs* actigraphy activity counts starting at *start_line*.

    Off-wrist samples (``offwrist == 1``) are replaced with NaN.  If the
    window is shorter than *n_epochs*, the result is right-padded with NaN.
    """

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip().str.lower()

    if "line" not in df.columns:
        raise ValueError(
            f"Expected a 'line' column in Actiwatch CSV '{csv_path}'. "
            f"Columns present: {df.columns.tolist()}"
        )
    if "activity" not in df.columns:
        raise ValueError(
            f"Expected an 'activity' column in Actiwatch CSV '{csv_path}'. "
            f"Columns present: {df.columns.tolist()}"
        )

    mask = df["line"] >= start_line
    if not mask.any():
        warnings.warn(
            f"act_start_line={start_line} is beyond the last row in '{csv_path.name}'. "
            f"Actigraphy will be all-NaN.",
            UserWarning,
            stacklevel=3,
        )
        return np.full(n_epochs, np.nan)

    window = df.loc[mask].head(n_epochs).copy()

    activity = window["activity"].to_numpy(dtype=float)

    if "offwrist" in window.columns:
        off = window["offwrist"].to_numpy(dtype=float)
        activity = np.where(off == 1, np.nan, activity)

    return _trim_or_pad(activity, n_epochs, fill_value=np.nan)


def _resample(signal: np.ndarray, native_hz: float, target_hz: float) -> np.ndarray:
    """Resample *signal* from *native_hz* to *target_hz*.

    Downsampling strategy (in order of preference):
      1. Integer-ratio block-averaging.
      2. ``scipy.signal.resample_poly`` (anti-aliased, arbitrary ratio).
      3. Block-averaging fallback when scipy is absent (emits a warning).

    Upsampling uses ``np.repeat`` for integer ratios and nearest-neighbour
    (sample-and-hold) otherwise.
    """
    if abs(native_hz - target_hz) < 1e-6:
        return signal.astype(float)

    ratio = native_hz / target_hz

    if native_hz > target_hz:
        if abs(ratio - round(ratio)) < 1e-3:
            factor = int(round(ratio))
            # Trailing samples that don't fill a complete block are dropped; up to
            # (factor - 1) samples may be lost at the end of the recording.
            n = (len(signal) // factor) * factor
            return signal[:n].astype(float).reshape(-1, factor).mean(axis=1)
        try:
            from math import gcd
            from scipy.signal import resample_poly
            up = int(round(target_hz * 1_000))
            down = int(round(native_hz * 1_000))
            g = gcd(up, down)
            return resample_poly(signal.astype(float), up // g, down // g)
        except ImportError:
            warnings.warn(
                f"scipy is not installed; falling back to block-averaging for "
                f"downsampling from {native_hz} Hz to {target_hz} Hz. "
                f"Install scipy for higher-quality anti-aliased resampling.",
                UserWarning,
                stacklevel=5,
            )
            factor = max(1, int(native_hz // target_hz))
            # Same trailing-sample truncation as the integer-ratio path above.
            n = (len(signal) // factor) * factor
            return signal[:n].astype(float).reshape(-1, factor).mean(axis=1)
    else:
        up_ratio = target_hz / native_hz
        if abs(up_ratio - round(up_ratio)) < 1e-3:
            return np.repeat(signal.astype(float), int(round(up_ratio)))
        n_out = int(round(len(signal) * target_hz / native_hz))
        indices = np.clip(
            np.floor(np.arange(n_out) * native_hz / target_hz).astype(int),
            0, len(signal) - 1,
        )
        return signal[indices].astype(float)


def _expand_epochs(epochs: np.ndarray, target_hz: float) -> np.ndarray:
    samples_per_epoch = int(round(EPOCH_S * target_hz))
    return np.repeat(epochs, samples_per_epoch)


def _trim_or_pad(arr: np.ndarray, target_len: int, fill_value: float) -> np.ndarray:
    if len(arr) >= target_len:
        return arr[:target_len]
    pad = np.full(target_len - len(arr), fill_value, dtype=float)
    return np.concatenate([arr.astype(float), pad])
