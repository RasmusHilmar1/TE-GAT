from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MNARConfig:
    # ------------------------------------------------------------------ #
    # Column names                                                         #
    # ------------------------------------------------------------------ #
    col_actigraphy: str = "actigraphy"
    col_spo2: str = "spo2"
    col_heart_rate: str = "heart_rate"
    col_sleep_stage: str = "sleep_stage"

    # ------------------------------------------------------------------ #
    # Rule 1 — movement-induced sensor disconnect                          #
    # ------------------------------------------------------------------ #
    actigraphy_percentile: float = 85.0
    # If set, this absolute activity-count value is used as the spike
    # threshold instead of the per-subject percentile.  A population-level
    # constant avoids the artefact where restless and quiet subjects both
    # lose the same fraction of data regardless of their true activity.
    actigraphy_threshold_abs: float | None = None
    movement_dropout_min_s: float = 30.0
    movement_dropout_max_s: float = 90.0
    hr_incidental_mask_prob: float = 0.05
    # Actigraphy epochs are 30 s wide; the true movement onset can fall
    # anywhere in that window.  This jitter (in seconds, must be >= 0)
    # shifts the dropout start by a uniform random offset in
    # [-jitter, +jitter], clipped to valid array bounds.
    actigraphy_onset_jitter_s: float = 15.0

    # ------------------------------------------------------------------ #
    # Rule 2 — low-perfusion (apnea severity) dropout                     #
    # ------------------------------------------------------------------ #
    spo2_threshold: float = 85.0
    perfusion_block_min_s: float = 10.0
    perfusion_block_max_s: float = 40.0

    # Temporal lag between the SpO2 threshold crossing and the sensor
    # dropout onset.  In a real pulse oximeter the signal does not vanish
    # the instant SpO2 drops; the sensor struggles for several seconds
    # before losing lock entirely.  A random lag drawn from
    # Uniform[lag_min, lag_max] is added to each trigger start so the
    # model still observes the true (low) SpO2 values during the lag
    # window and cannot treat the NaN onset as a perfect apnea marker.
    perfusion_onset_lag_min_s: float = 15.0
    perfusion_onset_lag_max_s: float = 45.0

    # ------------------------------------------------------------------ #
    # Budget-normalised false-positive padding                             #
    # ------------------------------------------------------------------ #
    # After Rules 1 and 2 place true-positive gaps, false-positive blocks
    # are injected per channel until the total gap fraction reaches
    # `target_gap_fraction`.  Low-severity subjects (few true-positive
    # gaps) receive more false positives; high-severity subjects receive
    # fewer.  This equalises the overall gap density across subjects so
    # the model cannot use NaN density as a proxy for apnea severity.
    #
    # The target should be set slightly above the gap fraction of the
    # most severe subjects after true-positive masking alone.
    target_gap_fraction: float = 0.15

    # ------------------------------------------------------------------ #
    # REM modulation (applied within Rule 2)                               #
    # ------------------------------------------------------------------ #
    rem_code: int = 5
    rem_perfusion_block_scale: float = 1.5

    # ------------------------------------------------------------------ #
    # Global budget                                                        #
    # ------------------------------------------------------------------ #
    # A warning is emitted if any target channel ends up with more than
    # this fraction of its samples masked.  Does not suppress the masking;
    # callers must decide how to handle over-masked subjects.
    max_missing_fraction: float = 0.70

    def __post_init__(self) -> None:
        if not (0.0 < self.actigraphy_percentile < 100.0):
            raise ValueError(
                f"actigraphy_percentile must be in (0, 100), got {self.actigraphy_percentile}"
            )
        if self.movement_dropout_min_s <= 0 or self.movement_dropout_max_s <= 0:
            raise ValueError("movement_dropout durations must be positive")
        if self.movement_dropout_min_s > self.movement_dropout_max_s:
            raise ValueError(
                "movement_dropout_min_s must be <= movement_dropout_max_s, "
                f"got {self.movement_dropout_min_s} > {self.movement_dropout_max_s}"
            )
        if not (0.0 <= self.hr_incidental_mask_prob <= 1.0):
            raise ValueError(
                f"hr_incidental_mask_prob must be in [0, 1], got {self.hr_incidental_mask_prob}"
            )
        if self.actigraphy_onset_jitter_s < 0:
            raise ValueError(
                f"actigraphy_onset_jitter_s must be >= 0, got {self.actigraphy_onset_jitter_s}"
            )
        if self.perfusion_block_min_s <= 0 or self.perfusion_block_max_s <= 0:
            raise ValueError("perfusion_block durations must be positive")
        if self.perfusion_block_min_s > self.perfusion_block_max_s:
            raise ValueError(
                "perfusion_block_min_s must be <= perfusion_block_max_s, "
                f"got {self.perfusion_block_min_s} > {self.perfusion_block_max_s}"
            )
        if not (0.0 < self.target_gap_fraction <= 1.0):
            raise ValueError(
                f"target_gap_fraction must be in (0, 1], got {self.target_gap_fraction}"
            )
        if self.perfusion_onset_lag_min_s < 0:
            raise ValueError(
                f"perfusion_onset_lag_min_s must be >= 0, got {self.perfusion_onset_lag_min_s}"
            )
        if self.perfusion_onset_lag_max_s < self.perfusion_onset_lag_min_s:
            raise ValueError(
                "perfusion_onset_lag_max_s must be >= perfusion_onset_lag_min_s, "
                f"got {self.perfusion_onset_lag_max_s} < {self.perfusion_onset_lag_min_s}"
            )
        if self.rem_perfusion_block_scale < 1.0:
            raise ValueError(
                f"rem_perfusion_block_scale must be >= 1.0, got {self.rem_perfusion_block_scale}"
            )
        if not (0.0 < self.max_missing_fraction <= 1.0):
            raise ValueError(
                f"max_missing_fraction must be in (0, 1], got {self.max_missing_fraction}"
            )

    @classmethod
    def for_mesa(cls, **overrides) -> MNARConfig:
        # Maps generic config fields to the actual signal labels used in
        # MESA wearable channels (SpO2 and HR from Nonin 8000, actigraphy
        # from Actiwatch).
        #
        # MESA sleep stage codes (from annotation/scoring files, merged in):
        #   0 = Wake,  1 = N1,  2 = N2,  3 = N3,  5 = REM
        mesa_defaults = dict(
            col_actigraphy="actigraphy",
            col_spo2="SpO2",               
            col_heart_rate="HR",           
            col_sleep_stage="sleep_stage", 
            rem_code=5,                    
        )
        mesa_defaults.update(overrides)
        return cls(**mesa_defaults)


def _sample_rate(df: pd.DataFrame) -> float:
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2:
        warnings.warn(
            "DataFrame index is not a DatetimeIndex or has fewer than 2 rows; "
            "assuming 1 Hz sample rate.",
            UserWarning,
            stacklevel=3,
        )
        return 1.0

    deltas = pd.Series(df.index).diff().dropna()
    median_delta_s = deltas.median().total_seconds()

    if median_delta_s <= 0:
        warnings.warn(
            "Median inter-sample interval is non-positive; assuming 1 Hz.",
            UserWarning,
            stacklevel=3,
        )
        return 1.0

    return 1.0 / median_delta_s


def _apply_block_mask(mask: np.ndarray, start: int, length: int) -> None:
    end = min(start + length, len(mask))
    mask[start:end] = True


def _trigger_start_indices(condition: np.ndarray) -> np.ndarray:
    condition = condition.astype(bool)
    if not condition.any():
        return np.array([], dtype=int)

    padded = np.concatenate(([False], condition, [False]))
    rising_edges = np.where(np.diff(padded.astype(int)) == 1)[0]
    return rising_edges


def _apply_rule1_movement(
    df: pd.DataFrame,
    masks: dict[str, np.ndarray],
    cfg: MNARConfig,
    rng: np.random.Generator,
    hz: float,
) -> None:
    """Rule 1: mask SpO₂ during high-movement epochs.

    Actigraphy spikes above the configured threshold (excluding REM, where
    movement is physiologically suppressed) trigger a contiguous block
    dropout on SpO₂.  Heart rate receives sparse incidental masking within
    the same window.

    Threshold selection
    -------------------
    If ``cfg.actigraphy_threshold_abs`` is set, that absolute activity-count
    value is used directly.  This is preferable for multi-subject training
    because a per-subject percentile threshold gives every subject the same
    masked fraction regardless of actual movement level.  The absolute
    threshold should be calibrated once on the population (e.g. the 85th
    percentile of activity counts pooled across all subjects).

    Onset jitter
    ------------
    Actigraphy epochs are 30 s wide; the true movement onset falls somewhere
    within that window.  Each dropout start is shifted by a random offset
    drawn from Uniform[−jitter, +jitter] (in samples) to break the regular
    grid-aligned dropout pattern.
    """
    if cfg.col_actigraphy not in df.columns:
        return

    actigraphy = df[cfg.col_actigraphy].to_numpy(dtype=float)
    valid = actigraphy[~np.isnan(actigraphy)]
    if len(valid) == 0:
        return

    if cfg.actigraphy_threshold_abs is not None:
        threshold = cfg.actigraphy_threshold_abs
    else:
        threshold = float(np.percentile(valid, cfg.actigraphy_percentile))

    spike_mask = actigraphy > threshold

    if cfg.col_sleep_stage in df.columns:
        spike_mask = spike_mask & (df[cfg.col_sleep_stage].to_numpy() != cfg.rem_code)

    min_samples = max(1, int(round(cfg.movement_dropout_min_s * hz)))
    max_samples = max(min_samples, int(round(cfg.movement_dropout_max_s * hz)))
    jitter_samples = int(round(cfg.actigraphy_onset_jitter_s * hz))
    n = len(actigraphy)

    # Refractory index: do not fire a new dropout block while the previous
    # one is still active.  This prevents consecutive high-actigraphy epochs
    # from stacking overlapping blocks that cause excessive masking.
    refractory_end: int = 0

    for raw_start in _trigger_start_indices(spike_mask):
        if raw_start < refractory_end:
            continue

        if jitter_samples > 0:
            offset = int(rng.integers(-jitter_samples, jitter_samples + 1))
            start = int(np.clip(raw_start + offset, 0, n - 1))
        else:
            start = raw_start

        block_len = int(rng.integers(min_samples, max_samples + 1))
        refractory_end = start + block_len

        # SpO2 is masked on movement because the Nonin probe is most
        # susceptible to dislodgement during limb movement.
        for ch in (cfg.col_spo2,):
            if ch in masks:
                _apply_block_mask(masks[ch], start, block_len)

        if cfg.col_heart_rate in masks:
            end = min(start + block_len, len(masks[cfg.col_heart_rate]))
            window_len = end - start
            masks[cfg.col_heart_rate][start:end] |= rng.random(window_len) < cfg.hr_incidental_mask_prob


def _apply_rule2_perfusion(
    df: pd.DataFrame,
    masks: dict[str, np.ndarray],
    cfg: MNARConfig,
    rng: np.random.Generator,
    hz: float,
) -> None:
    """Rule 2: mask SpO₂ and heart rate after a physiological lag following desaturation.

    Only true-positive triggers (genuine desaturation events) are placed here.
    False-positive padding is handled separately by :func:`_apply_budget_padding`
    to equalise per-subject gap density.

    A random lag of ``[perfusion_onset_lag_min_s, perfusion_onset_lag_max_s]``
    seconds is inserted between the SpO₂ threshold crossing and the NaN block
    so the model observes the true low-SpO₂ values before the sensor drops out.
    Blocks are extended in REM sleep via ``rem_perfusion_block_scale``.
    """
    if cfg.col_spo2 not in df.columns:
        return

    spo2 = df[cfg.col_spo2].to_numpy(dtype=float)
    n = len(spo2)
    sleep_stage = (
        df[cfg.col_sleep_stage].to_numpy()
        if cfg.col_sleep_stage in df.columns
        else np.zeros(n, dtype=int)
    )

    base_min = max(1, int(round(cfg.perfusion_block_min_s * hz)))
    base_max = max(base_min, int(round(cfg.perfusion_block_max_s * hz)))
    rem_max  = max(base_max, int(round(cfg.perfusion_block_max_s * cfg.rem_perfusion_block_scale * hz)))

    lag_min = max(0, int(round(cfg.perfusion_onset_lag_min_s * hz)))
    lag_max = max(lag_min, int(round(cfg.perfusion_onset_lag_max_s * hz)))

    target_cols_present = [
        c for c in (cfg.col_spo2, cfg.col_heart_rate) if c in masks
    ]

    for start in _trigger_start_indices(spo2 < cfg.spo2_threshold):
        in_rem = int(np.clip(start, 0, n - 1))
        in_rem = sleep_stage[in_rem] == cfg.rem_code
        effective_max = rem_max if in_rem else base_max
        block_len = int(rng.integers(base_min, effective_max + 1))
        lag = int(rng.integers(lag_min, lag_max + 1)) if lag_max > lag_min else lag_min
        actual_start = int(np.clip(start + lag, 0, n - 1))
        for ch in target_cols_present:
            _apply_block_mask(masks[ch], actual_start, block_len)


def _apply_budget_padding(
    masks: dict[str, np.ndarray],
    cfg: MNARConfig,
    rng: np.random.Generator,
    hz: float,
) -> None:
    """Inject false-positive dropout blocks until each channel reaches the target gap fraction.

    After Rules 1 and 2 place physiologically-motivated (true-positive) gaps,
    this function pads each channel with additional randomly-placed blocks so
    that every subject ends up with approximately ``cfg.target_gap_fraction``
    total gap density.  Low-severity subjects (few true-positive gaps) receive
    more false positives; high-severity subjects (many true-positive gaps)
    receive fewer or none.  This eliminates the correlation between overall
    NaN density and apnea severity.

    Block sizes match Rule 2 (perfusion_block_min/max_s) so the false-positive
    gaps are visually and statistically indistinguishable from true perfusion
    dropouts.
    """
    base_min = max(1, int(round(cfg.perfusion_block_min_s * hz)))
    base_max = max(base_min, int(round(cfg.perfusion_block_max_s * hz)))

    for ch, mask in masks.items():
        n = len(mask)
        target_masked = int(round(cfg.target_gap_fraction * n))
        current_masked = int(mask.sum())

        if current_masked >= target_masked:
            continue

        deficit = target_masked - current_masked
        # Pre-compute candidate start positions: samples not yet masked.
        unmasked = np.where(~mask)[0]
        if len(unmasked) == 0:
            continue

        placed = 0
        max_attempts = deficit * 3  # safety limit
        attempts = 0
        while placed < deficit and attempts < max_attempts:
            attempts += 1
            start = int(rng.choice(unmasked))
            block_len = int(rng.integers(base_min, base_max + 1))
            end = min(start + block_len, n)
            new_masked = int((~mask[start:end]).sum())
            mask[start:end] = True
            placed += new_masked
            # Refresh unmasked candidates periodically to avoid stale picks.
            if attempts % 50 == 0:
                unmasked = np.where(~mask)[0]
                if len(unmasked) == 0:
                    break


def apply_mnar_masking(
    df: pd.DataFrame,
    config: MNARConfig | None = None,
    random_seed: int | None = None,
    return_masks: bool = False,
) -> Union[pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame]]:
    """Apply physiologically-motivated MNAR masking to a wearable-signal DataFrame.

    Two rules are applied in sequence (only wearable channels — SpO₂ and HR —
    are masked):

    * **Rule 1 — movement** : high-actigraphy epochs trigger a contiguous block
      dropout on SpO₂, with sparse incidental masking on heart rate.
      A refractory period prevents consecutive movement bouts from stacking
      overlapping blocks.
    * **Rule 2 — perfusion** : desaturation events (SpO₂ < threshold) trigger
      contiguous block dropout on SpO₂ and heart rate, but only after a
      physiological lag of ``[perfusion_onset_lag_min_s, perfusion_onset_lag_max_s]``
      seconds.  During this lag the model still observes the true low SpO₂
      values, so the NaN block marks sensor *failure* rather than apnea *onset*.
      Blocks are extended in REM sleep via ``rem_perfusion_block_scale``.

    After both rules, **budget-normalised padding** injects false-positive
    dropout blocks until each channel reaches ``target_gap_fraction``.
    Low-severity subjects receive more padding; high-severity subjects receive
    less.  This equalises per-subject gap density so the model cannot use NaN
    density as a proxy for apnea severity.

    All rules read trigger values from the original clean *df*.  Masks
    are accumulated independently and applied only at the end, so no rule's
    triggers are contaminated by another rule's masking.

    Parameters
    ----------
    df:
        Time-indexed PSG DataFrame as produced by :func:`~mesa_loader.load_mesa_subject`.
        Column names must match those configured in *config*.
    config:
        Masking parameters.  Defaults to ``MNARConfig()``; use
        ``MNARConfig.for_mesa()`` when the DataFrame comes from the MESA loader.
    random_seed:
        Seed for :class:`numpy.random.Generator`.  ``None`` (default) draws
        from the OS entropy pool, giving different results each call.  Pass an
        integer (e.g. ``42``) for reproducible output.
    return_masks:
        If ``True``, also return a boolean DataFrame of the same shape as *df*
        where ``True`` indicates a position that was masked to NaN.  Useful for
        auditing masking patterns and for computing imputation metrics.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with masked samples replaced by ``NaN``.
    pd.DataFrame (only when ``return_masks=True``)
        Boolean mask DataFrame aligned to *df*.  ``True`` = masked position.
    """
    if config is None:
        config = MNARConfig()

    rng = np.random.default_rng(random_seed)
    hz  = _sample_rate(df)
    n   = len(df)

    target_channels = (
        config.col_spo2,
        config.col_heart_rate,
    )
    masks: dict[str, np.ndarray] = {
        ch: np.zeros(n, dtype=bool)
        for ch in target_channels
        if ch in df.columns
    }

    if not masks:
        warnings.warn(
            f"None of the configured signal columns "
            f"({', '.join(repr(c) for c in target_channels)}) were found in the "
            f"DataFrame (columns: {df.columns.tolist()}). No masking will be applied. "
            f"Did you mean to use MNARConfig.for_mesa()?",
            UserWarning,
            stacklevel=2,
        )
        out = df.copy()
        if return_masks:
            empty_mask = pd.DataFrame(False, index=df.index, columns=df.columns)
            return out, empty_mask
        return out

    _apply_rule1_movement(df, masks, config, rng, hz)
    _apply_rule2_perfusion(df, masks, config, rng, hz)
    _apply_budget_padding(masks, config, rng, hz)

    # Audit missingness budget before writing output.
    over_budget = {
        ch: float(m.mean())
        for ch, m in masks.items()
        if m.mean() > config.max_missing_fraction
    }
    if over_budget:
        detail = ", ".join(
            f"{ch}={frac:.1%}" for ch, frac in over_budget.items()
        )
        warnings.warn(
            f"The following channels exceed the max_missing_fraction="
            f"{config.max_missing_fraction:.0%} budget after masking: {detail}. "
            f"Consider reviewing the masking parameters or excluding this subject.",
            UserWarning,
            stacklevel=2,
        )

    out = df.copy()
    for ch, mask in masks.items():
        out[ch] = np.where(mask, np.nan, out[ch].to_numpy(dtype=float))

    if return_masks:
        mask_df = pd.DataFrame(False, index=df.index, columns=df.columns)
        for ch, mask in masks.items():
            mask_df[ch] = mask
        return out, mask_df

    return out


# Columns that carry metadata / labels rather than physiological signals.
# MCAR noise should never touch these, regardless of dtype.
_METADATA_COLUMNS: frozenset[str] = frozenset(
    {"sleep_stage", "actigraphy"}
)


def apply_mcar_noise(
    df: pd.DataFrame,
    channels: list[str] | None = None,
    rate: float = 0.07,
    random_seed: int | None = None,
) -> pd.DataFrame:
    """Apply Missing Completely At Random (MCAR) dropout to physiological channels.

    Real wearable recordings contain unstructured dropout caused by Bluetooth
    disconnections, battery failures, software glitches, and brief probe
    dislodgements that have nothing to do with respiratory physiology.  This
    layer adds purely random missingness on top of the structured MNAR gaps
    to match that real-world baseline.

    Call this function **after** ``apply_mnar_masking``, never before, so that
    the random drops are layered on top of the already-structured MNAR gaps
    rather than being absorbed into them.

    Parameters
    ----------
    df:
        PSG DataFrame — typically the output of :func:`apply_mnar_masking`.
        The MCAR step is applied only to currently-observed (non-NaN) samples,
        so the total missingness fraction increases by roughly *rate* × the
        fraction of samples that survived MNAR masking.
    channels:
        List of column names to apply MCAR dropout to.  If ``None`` (default),
        all columns with a floating-point dtype that are not metadata columns
        (``sleep_stage``, ``actigraphy``) are targeted.
    rate:
        Fraction of **currently-observed** samples to randomly set to NaN per
        channel.  Each sample is dropped independently with this probability
        (i.e., a Bernoulli draw with ``p = rate``).  The default of ``0.07``
        (7%) adds a modest but meaningful MCAR layer.  Values in [0.05, 0.10]
        are recommended; going above 0.15 may over-degrade signal quality for
        short apnea windows.
    random_seed:
        Seed for :class:`numpy.random.Generator`.  ``None`` (default) draws
        from the OS entropy pool.  Pass an integer for reproducible output.

    Returns
    -------
    pd.DataFrame
        Copy of *df* with additional randomly-placed NaNs in the target
        channels.  All other columns are unchanged.

    Examples
    --------
    Typical usage immediately after MNAR masking::

        masked_df = apply_mnar_masking(df, config=MNARConfig.for_mesa())
        noisy_df  = apply_mcar_noise(masked_df, rate=0.07, random_seed=42)
    """
    if not (0.0 <= rate <= 1.0):
        raise ValueError(f"rate must be in [0, 1], got {rate}")

    if channels is None:
        channels = [
            col for col in df.columns
            if col not in _METADATA_COLUMNS
            and pd.api.types.is_float_dtype(df[col])
        ]

    missing = [ch for ch in channels if ch not in df.columns]
    if missing:
        warnings.warn(
            f"apply_mcar_noise: the following requested channels were not found "
            f"in the DataFrame and will be skipped: {missing}",
            UserWarning,
            stacklevel=2,
        )
        channels = [ch for ch in channels if ch in df.columns]

    if not channels or rate == 0.0:
        return df.copy()

    rng = np.random.default_rng(random_seed)
    out = df.copy()

    for ch in channels:
        col = out[ch].to_numpy(dtype=float, copy=True)
        observed = ~np.isnan(col)
        # Draw Bernoulli only over currently-observed positions so that
        # the rate is relative to surviving signal, not total samples.
        drop = np.zeros(len(col), dtype=bool)
        drop[observed] = rng.random(observed.sum()) < rate
        col[drop] = np.nan
        out[ch] = col

    return out
