"""Run whole-night apnea inference on a single subject.

Slides windows across the full recording, scores each with the trained
TA-GAT model, and produces a severity assessment.

Usage
-----
::

    # With synthetic data
    python3 -m src.training.inference \\
        --checkpoint checkpoints/best_model.pt \\
        --data-dir data/synthetic \\
        --subject-id 42

    # With real MESA data (same interface)
    python3 -m src.training.inference \\
        --checkpoint checkpoints/best_model.pt \\
        --data-dir /path/to/mesa \\
        --subject-id 6

    # Or pass file paths directly
    python3 -m src.training.inference \\
        --checkpoint checkpoints/best_model.pt \\
        --edf path/to/file.edf \\
        --staging path/to/staging.xml \\
        --actigraphy path/to/actigraphy.csv \\
        --overlap path/to/overlap.csv \\
        --subject-id 6
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.training.dataset import build_signal_array

from src.models import TAGAT as TAGAT_DUAL
from src.models.tagat_noComment import TAGAT as TAGAT_GAT_ONLY
from src.preprocessing.mesa_loader import get_act_start_line, load_mesa_subject
from src.preprocessing.mnar_masking import (
    MNARConfig,
    apply_mcar_noise,
    apply_mnar_masking,
)
from src.training.dataset import SIGNAL_CHANNELS

# AHI severity categories (AASM clinical standard)
_SEVERITY_BANDS = [
    (0, 5, "Normal", "No significant sleep apnea"),
    (5, 15, "Mild", "Mild sleep apnea"),
    (15, 30, "Moderate", "Moderate sleep apnea"),
    (30, float("inf"), "Severe", "Severe sleep apnea"),
]


@dataclass
class WindowResult:
    """Result for a single sliding window."""
    start_sec: float
    end_sec: float
    start_time: str
    probability: float
    positive: bool
    patch_probabilities: list[float]


@dataclass
class NightReport:
    """Whole-night apnea assessment."""
    subject_id: int
    recording_duration_h: float
    n_windows: int
    n_positive: int
    positive_fraction: float
    mean_probability: float
    estimated_ahi: float
    severity_label: str
    severity_description: str
    windows: list[WindowResult]


def load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[nn.Module, dict, dict]:
    """Load a trained TA-GAT model and normalization stats from checkpoint."""
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    args = ckpt["args"]

    TAGAT = TAGAT_GAT_ONLY if args.get("gat_only", False) else TAGAT_DUAL
    model = TAGAT(
        n_channels=len(SIGNAL_CHANNELS),
        n_patches=args["n_patches"],
        te_dim=args["te_dim"],
        hid_dim=args["hid_dim"],
        n_gat_heads=args["n_gat_heads"],
        n_gat_layers=args["n_gat_layers"],
        history=args["window_sec"],
        dropout=0.0,
        patch_mode=args.get("patch_mode", "adaptive"),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    norm_stats = {
        "mean": np.array(ckpt.get("norm_mean", [0.0] * len(SIGNAL_CHANNELS)), dtype=np.float32),
        "std": np.array(ckpt.get("norm_std", [1.0] * len(SIGNAL_CHANNELS)), dtype=np.float32),
    }
    # Use tuned threshold from training if available
    args["tuned_threshold"] = ckpt.get("tuned_threshold", 0.5)
    return model, args, norm_stats


def load_subject(
    data_dir: Path | None = None,
    subject_id: int | None = None,
    edf_path: str | None = None,
    staging_path: str | None = None,
    actigraphy_path: str | None = None,
    overlap_path: str | None = None,
    target_hz: float = 4.0,
    apply_masking: bool = True,
) -> pd.DataFrame:
    """Load a subject either from a data directory or explicit file paths."""
    if data_dir is not None and subject_id is not None:
        sid_str = f"{subject_id:04d}"
        overlap = data_dir / "overlap.csv"
        edf = data_dir / "edf" / f"mesa-sleep-{sid_str}.edf"
        staging = data_dir / "staging" / f"mesa-sleep-{sid_str}-nsrr.xml"
        actigraphy = data_dir / "actigraphy" / f"mesa-sleep-{sid_str}.csv"
    elif all(p is not None for p in [edf_path, staging_path, actigraphy_path, overlap_path]):
        overlap = Path(overlap_path)
        edf = Path(edf_path)
        staging = Path(staging_path)
        actigraphy = Path(actigraphy_path)
    else:
        raise ValueError("Provide either --data-dir + --subject-id, or all file paths")

    act_start = get_act_start_line(overlap, mesaid=subject_id)
    df = load_mesa_subject(
        edf_path=edf,
        staging_path=staging,
        actigraphy_path=actigraphy,
        act_start_line=act_start,
        target_hz=target_hz,
    )

    if apply_masking:
        cfg = MNARConfig.for_mesa()
        df = apply_mnar_masking(df, config=cfg, random_seed=subject_id)
        df = apply_mcar_noise(df, rate=0.03, random_seed=subject_id + 10000)

    return df


def prepare_window(
    signals: np.ndarray,
    mask: np.ndarray,
    start: int,
    window_len: int,
    window_sec: float,
    device: torch.device,
    native_rates: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract one window and prepare tensors for the model.

    When ``native_rates`` is True, each channel's observed samples are packed
    to the front of its row with their actual timestamps inside the window,
    and the remaining positions are padded with mask=0. This matches the
    proper APN-style per-channel observation grids used at training time.
    """
    raw_x = signals[:, start : start + window_len]
    raw_m = mask[:, start : start + window_len]

    if native_rates:
        N, L = raw_x.shape
        time_grid = np.linspace(0, window_sec, L, dtype=np.float32)
        x = np.zeros((N, L), dtype=np.float32)
        m = np.zeros((N, L), dtype=np.float32)
        t = np.zeros((N, L), dtype=np.float32)
        for ch in range(N):
            obs_idx = np.where(raw_m[ch] > 0.5)[0]
            n_obs = obs_idx.size
            if n_obs > 0:
                x[ch, :n_obs] = raw_x[ch, obs_idx]
                m[ch, :n_obs] = 1.0
                t[ch, :n_obs] = time_grid[obs_idx]
    else:
        x = raw_x
        m = raw_m
        t = np.broadcast_to(
            np.linspace(0, window_sec, window_len, dtype=np.float32),
            x.shape,
        ).copy()

    return (
        torch.from_numpy(x).unsqueeze(0).to(device),
        torch.from_numpy(m).unsqueeze(0).to(device),
        torch.from_numpy(t).unsqueeze(0).to(device),
    )


def run_inference(
    model: nn.Module,
    df: pd.DataFrame,
    subject_id: int,
    norm_stats: dict | None = None,
    window_sec: float = 120.0,
    stride_sec: float = 30.0,
    target_hz: float = 4.0,
    threshold: float = 0.5,
    device: torch.device = torch.device("cpu"),
    native_rates: bool = False,
) -> NightReport:
    """Run sliding-window inference across a full night recording."""
    window_len = int(round(window_sec * target_hz))
    stride_len = int(round(stride_sec * target_hz))

    # Extract signals (including derived channels: SpO2_delta, HR_std)
    signals, mask = build_signal_array(
        df, target_hz=target_hz, actigraphy_native_30s=native_rates,
    )

    # Apply same normalization as training
    if norm_stats is not None:
        for i in range(len(SIGNAL_CHANNELS)):
            signals[i] = (signals[i] - norm_stats["mean"][i]) / norm_stats["std"][i]
            signals[i] *= mask[i]  # re-zero masked positions

    n_samples = signals.shape[1]
    duration_s = n_samples / target_hz
    start_time = df.index[0] if isinstance(df.index, pd.DatetimeIndex) else None

    # Slide windows
    windows = []
    start = 0
    with torch.no_grad():
        while start + window_len <= n_samples:
            x, m, t = prepare_window(
                signals, mask, start, window_len, window_sec, device,
                native_rates=native_rates,
            )
            window_logit, patch_logits = model(x, m, t)

            prob = torch.sigmoid(window_logit).item()
            patch_probs = torch.sigmoid(patch_logits).squeeze(0).tolist()

            window_start_sec = start / target_hz
            window_end_sec = (start + window_len) / target_hz

            if start_time is not None:
                time_str = (start_time + pd.Timedelta(seconds=window_start_sec)).strftime("%H:%M:%S")
            else:
                time_str = f"{window_start_sec:.0f}s"

            windows.append(WindowResult(
                start_sec=window_start_sec,
                end_sec=window_end_sec,
                start_time=time_str,
                probability=prob,
                positive=prob >= threshold,
                patch_probabilities=patch_probs,
            ))
            start += stride_len

    # Aggregate results
    n_positive = sum(w.positive for w in windows)
    n_windows = len(windows)
    positive_fraction = n_positive / max(n_windows, 1)
    mean_prob = np.mean([w.probability for w in windows]) if windows else 0.0

    # Estimate AHI: positive windows per hour of recording
    # Each positive window ~ 1 apnea event in that window's time span
    duration_h = duration_s / 3600
    estimated_ahi = n_positive / max(duration_h, 0.01)

    # Severity classification
    severity_label, severity_desc = "Unknown", ""
    for lo, hi, label, desc in _SEVERITY_BANDS:
        if lo <= estimated_ahi < hi:
            severity_label = label
            severity_desc = desc
            break

    return NightReport(
        subject_id=subject_id,
        recording_duration_h=round(duration_h, 2),
        n_windows=n_windows,
        n_positive=n_positive,
        positive_fraction=round(positive_fraction, 4),
        mean_probability=round(mean_prob, 4),
        estimated_ahi=round(estimated_ahi, 1),
        severity_label=severity_label,
        severity_description=severity_desc,
        windows=windows,
    )


def print_report(report: NightReport) -> None:
    """Print a human-readable report."""
    print("=" * 60)
    print(f"  TA-GAT Sleep Apnea Assessment — Subject {report.subject_id}")
    print("=" * 60)
    print(f"  Recording duration:  {report.recording_duration_h:.1f} hours")
    print(f"  Windows analyzed:    {report.n_windows}")
    print(f"  Positive windows:    {report.n_positive} ({report.positive_fraction:.1%})")
    print(f"  Mean apnea prob:     {report.mean_probability:.3f}")
    print()
    print(f"  Estimated AHI:       {report.estimated_ahi:.1f} events/hour")
    print(f"  Severity:            {report.severity_label}")
    print(f"  Assessment:          {report.severity_description}")
    print("=" * 60)

    # Timeline: show windows with highest apnea probability
    print("\n  Top 10 highest-risk windows:")
    print(f"  {'Time':>10s}  {'Prob':>6s}  {'Bar'}")
    print(f"  {'-'*10}  {'-'*6}  {'-'*30}")

    sorted_windows = sorted(report.windows, key=lambda w: w.probability, reverse=True)
    for w in sorted_windows[:10]:
        bar = "#" * int(w.probability * 30)
        marker = " *" if w.positive else ""
        print(f"  {w.start_time:>10s}  {w.probability:.3f}  {bar}{marker}")

    # Temporal density: show apnea probability across the night
    print("\n  Apnea probability timeline (30-min blocks):")
    print(f"  {'Block':>12s}  {'Avg prob':>8s}  {'Positive':>8s}  {'Bar'}")
    print(f"  {'-'*12}  {'-'*8}  {'-'*8}  {'-'*30}")

    block_sec = 1800  # 30 min
    max_sec = max(w.end_sec for w in report.windows) if report.windows else 0
    block_start = 0
    while block_start < max_sec:
        block_end = block_start + block_sec
        block_windows = [
            w for w in report.windows
            if w.start_sec >= block_start and w.start_sec < block_end
        ]
        if block_windows:
            avg_p = np.mean([w.probability for w in block_windows])
            n_pos = sum(w.positive for w in block_windows)
            bar = "#" * int(avg_p * 30)

            # Format time range
            h1, m1 = int(block_start // 3600), int((block_start % 3600) // 60)
            h2, m2 = int(block_end // 3600), int((block_end % 3600) // 60)
            time_range = f"{h1}:{m1:02d}-{h2}:{m2:02d}"

            print(f"  {time_range:>12s}  {avg_p:>8.3f}  {n_pos:>5d}/{len(block_windows):<2d}  {bar}")
        block_start = block_end

    print()


def plot_report(report: NightReport, output_path: str | Path) -> None:
    """Generate a probability-over-time plot for the whole night."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from datetime import datetime, timedelta

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    times_sec = [w.start_sec for w in report.windows]
    probs = [w.probability for w in report.windows]

    # Convert to clock times if available (HH:MM:SS format in start_time)
    try:
        base = datetime.strptime(report.windows[0].start_time, "%H:%M:%S")
        clock_times = [
            base + timedelta(seconds=t - times_sec[0]) for t in times_sec
        ]
        use_clock = True
    except (ValueError, IndexError):
        clock_times = None
        use_clock = False

    fig, axes = plt.subplots(3, 1, figsize=(14, 8), height_ratios=[3, 1, 1],
                             sharex=True)
    fig.suptitle(
        f"TA-GAT Apnea Assessment — Subject {report.subject_id}\n"
        f"Est. AHI: {report.estimated_ahi:.1f}  |  "
        f"Severity: {report.severity_label}  |  "
        f"Duration: {report.recording_duration_h:.1f}h",
        fontsize=13, fontweight="bold",
    )

    x_vals = clock_times if use_clock else times_sec

    # --- Panel 1: Probability timeline ---
    ax1 = axes[0]
    ax1.fill_between(x_vals, probs, alpha=0.3, color="steelblue")
    ax1.plot(x_vals, probs, linewidth=0.8, color="steelblue")
    ax1.axhline(y=report.mean_probability, color="gray", linestyle="--",
                linewidth=0.8, label=f"Mean: {report.mean_probability:.3f}")
    ax1.axhline(y=0.5, color="red", linestyle=":", linewidth=0.8,
                label="Threshold: 0.5")
    ax1.set_ylabel("Apnea Probability")
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Binary classification ---
    ax2 = axes[1]
    positives = [1 if w.positive else 0 for w in report.windows]
    colors = ["#d32f2f" if p else "#e0e0e0" for p in positives]
    ax2.bar(x_vals, positives, width=timedelta(seconds=30) if use_clock else 30,
            color=colors, edgecolor="none")
    ax2.set_ylabel("Apnea\nDetected")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["No", "Yes"])
    ax2.set_ylim(-0.1, 1.3)
    ax2.grid(True, alpha=0.3, axis="x")

    # --- Panel 3: 30-min rolling density ---
    ax3 = axes[2]
    # Compute rolling positive rate over ~30 min windows
    roll_window = max(1, int(1800 / (times_sec[1] - times_sec[0])) if len(times_sec) > 1 else 60)
    rolling_rate = pd.Series(positives).rolling(roll_window, center=True, min_periods=1).mean()
    ax3.fill_between(x_vals, rolling_rate, alpha=0.4, color="#ff7043")
    ax3.plot(x_vals, rolling_rate, linewidth=1, color="#d84315")
    ax3.set_ylabel("Event\nDensity")
    ax3.set_ylim(-0.02, 1.02)
    ax3.grid(True, alpha=0.3)

    if use_clock:
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax3.set_xlabel("Time of Night")
        fig.autofmt_xdate()
    else:
        ax3.set_xlabel("Seconds from Recording Start")

    plt.tight_layout()
    fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="TA-GAT whole-night apnea inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained model checkpoint")
    parser.add_argument("--subject-id", type=int, required=True)

    # Option 1: data directory (synthetic or real, same structure)
    parser.add_argument("--data-dir", type=str, default=None)

    # Option 2: explicit file paths
    parser.add_argument("--edf", type=str, default=None)
    parser.add_argument("--staging", type=str, default=None)
    parser.add_argument("--actigraphy", type=str, default=None)
    parser.add_argument("--overlap", type=str, default=None)

    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Classification threshold (default 0.5)")
    parser.add_argument("--no-masking", action="store_true",
                        help="Skip MNAR/MCAR masking (use raw signals)")
    parser.add_argument("--target-hz", type=float, default=4.0)
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip generating the probability plot")
    parser.add_argument("--plot-output", type=str, default=None,
                        help="Path to save plot (default: plots/subject_{id}_apnea.png)")

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"Loading model from {args.checkpoint}...")
    model, model_args, norm_stats = load_model(args.checkpoint, device)

    # Honor the training-time native-rates flag stored in the checkpoint args.
    native_rates = bool(model_args.get("native_rates", False))
    effective_target_hz = 1.0 if native_rates else args.target_hz

    print(f"Loading subject {args.subject_id}...")
    df = load_subject(
        data_dir=Path(args.data_dir) if args.data_dir else None,
        subject_id=args.subject_id,
        edf_path=args.edf,
        staging_path=args.staging,
        actigraphy_path=args.actigraphy,
        overlap_path=args.overlap,
        target_hz=effective_target_hz,
        apply_masking=not args.no_masking,
    )

    print(f"Running inference ({df.shape[0]} samples, {df.shape[0]/effective_target_hz/3600:.1f}h)...")
    report = run_inference(
        model=model,
        df=df,
        subject_id=args.subject_id,
        norm_stats=norm_stats,
        window_sec=model_args["window_sec"],
        stride_sec=model_args["stride_sec"],
        target_hz=effective_target_hz,
        threshold=args.threshold if args.threshold != 0.5 else model_args.get("tuned_threshold", 0.5),
        device=device,
        native_rates=native_rates,
    )

    used_thresh = args.threshold if args.threshold != 0.5 else model_args.get("tuned_threshold", 0.5)
    print(f"  Using threshold: {used_thresh:.2f}")
    print_report(report)

    if not args.no_plot:
        plot_path = args.plot_output or f"plots/subject_{args.subject_id}_apnea.png"
        plot_report(report, plot_path)


if __name__ == "__main__":
    main()
