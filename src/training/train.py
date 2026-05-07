"""Training script for TA-GAT.

Works identically with synthetic or real MESA data — just point
``--data-dir`` at the right folder.

Usage
-----
Synthetic::

    python3 -m src.training.train --data-dir data/synthetic --epochs 10

Production (real MESA data)::

    python3 -m src.training.train --data-dir /path/to/mesa --epochs 50

The only requirement is that ``data-dir`` contains:
    edf/mesa-sleep-XXXX.edf
    staging/mesa-sleep-XXXX-nsrr.xml
    actigraphy/mesa-sleep-XXXX.csv
    overlap.csv
    cohort_metadata.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from src.models import TAGAT as TAGAT_DUAL
from src.models.tagat_noComment import TAGAT as TAGAT_GAT_ONLY
from src.preprocessing.mesa_loader import get_act_start_line, load_mesa_subject
from src.preprocessing.mnar_masking import (
    MNARConfig,
    apply_mcar_noise,
    apply_mnar_masking,
)
from src.training.dataset import ApneaWindowDataset


# ------------------------------------------------------------------ #
# Data loading                                                         #
# ------------------------------------------------------------------ #

def load_all_subjects(
    data_dir: Path,
    target_hz: float = 4.0,
    mnar_seed: int = 42,
    mcar_rate: float = 0.03,
    max_subjects: int | None = None,
) -> tuple[list[pd.DataFrame], list[Path], pd.DataFrame]:
    """Load all subjects from a MESA-format data directory.

    Applies MNAR masking + MCAR noise to each subject.
    Works identically for synthetic and real data.

    Returns
    -------
    tuple[list[pd.DataFrame], list[Path], pd.DataFrame]
        DataFrames, staging XML paths (for event parsing), and metadata.
    """
    meta = pd.read_csv(data_dir / "cohort_metadata.csv")
    # Normalise column names to lowercase so MESAID/mesaID/Mesaid all resolve.
    meta.columns = meta.columns.str.strip().str.lower()
    if "mesaid" not in meta.columns:
        raise ValueError(
            f"cohort_metadata.csv is missing a 'mesaid' column. "
            f"Columns present: {meta.columns.tolist()}"
        )
    if max_subjects is not None:
        meta = meta.head(max_subjects)
    overlap_path = data_dir / "overlap.csv"
    cfg = MNARConfig.for_mesa()

    dataframes = []
    staging_paths = []
    skipped: list[tuple[int, str]] = []
    for i, row in meta.iterrows():
        sid = int(row["mesaid"])
        sid_str = f"{sid:04d}"

        staging_path = data_dir / "staging" / f"mesa-sleep-{sid_str}-nsrr.xml"
        try:
            act_start = get_act_start_line(overlap_path, mesaid=sid)
            if act_start is None:
                skipped.append((sid, "no actigraphy start line"))
                continue
            df = load_mesa_subject(
                edf_path=data_dir / "edf" / f"mesa-sleep-{sid_str}.edf",
                staging_path=staging_path,
                actigraphy_path=data_dir / "actigraphy" / f"mesa-sleep-{sid_str}.csv",
                act_start_line=act_start,
                target_hz=target_hz,
            )
        except (OSError, ValueError, FileNotFoundError) as e:
            # Common causes: corrupted EDF (filesize mismatch), missing staging
            # or actigraphy file, malformed XML. Skip and continue rather than
            # crashing a multi-hour training run on a single bad subject.
            skipped.append((sid, f"{type(e).__name__}: {e}"))
            continue

        # Apply masking (different seed per subject for variety)
        df = apply_mnar_masking(df, config=cfg, random_seed=mnar_seed + sid)
        df = apply_mcar_noise(df, rate=mcar_rate, random_seed=mnar_seed + sid + 10000)

        dataframes.append(df)
        staging_paths.append(staging_path)

        if (i + 1) % 50 == 0:
            print(f"  Loaded {i + 1}/{len(meta)} subjects")

    print(f"Loaded {len(dataframes)} subjects from {data_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} subjects:")
        for sid, reason in skipped[:10]:
            print(f"  mesaid={sid:04d}: {reason}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")
    return dataframes, staging_paths, meta


# ------------------------------------------------------------------ #
# Loss                                                                 #
# ------------------------------------------------------------------ #

def sigmoid_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Focal loss for binary classification (operates on raw logits).

    Down-weights easy examples so the model focuses on hard / ambiguous windows.
    """
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    focal_weight = (1 - p_t) ** gamma

    # Apply alpha balancing: alpha for positives, (1-alpha) for negatives.
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)

    # Optionally apply pos_weight — interpolated by soft target value
    # so partially-positive windows get proportional weighting.
    if pos_weight is not None:
        pw = pos_weight.squeeze()
        weight = 1.0 + (pw - 1.0) * targets  # 1.0 at target=0, pw at target=1
        focal_weight = focal_weight * weight

    loss = alpha_t * focal_weight * ce
    return loss.mean()


# ------------------------------------------------------------------ #
# Training loop                                                        #
# ------------------------------------------------------------------ #

def train_one_epoch(
    model: TAGAT,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: torch.Tensor,
    scheduler: object | None = None,
    mixup_alpha: float = 0.0,
) -> dict[str, float]:
    """Train for one epoch, return average losses."""
    model.train()
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        t = batch["t"].to(device)
        label = batch["label"].to(device)

        # Mixup: interpolate between shuffled pairs of samples.
        # Works naturally with soft labels — label_mix = λ*label_a + (1-λ)*label_b.
        if mixup_alpha > 0.0 and x.size(0) > 1:
            lam = np.random.beta(mixup_alpha, mixup_alpha)
            perm = torch.randperm(x.size(0), device=device)
            x = lam * x + (1 - lam) * x[perm]
            mask = lam * mask + (1 - lam) * mask[perm]
            label = lam * label + (1 - lam) * label[perm]

        window_logit, patch_logits = model(x, mask, t)

        loss = sigmoid_focal_loss(window_logit, label, pos_weight=pos_weight)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        n_batches += 1

    return {"loss": total_loss / max(n_batches, 1)}


@torch.no_grad()
def evaluate(
    model: TAGAT,
    loader: DataLoader,
    device: torch.device,
    pos_weight: torch.Tensor,
) -> dict[str, float]:
    """Evaluate on a validation set."""
    model.eval()

    all_logits, all_labels = [], []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        x = batch["x"].to(device)
        mask = batch["mask"].to(device)
        t = batch["t"].to(device)
        label = batch["label"].to(device)

        window_logit, _ = model(x, mask, t)
        loss = sigmoid_focal_loss(window_logit, label, pos_weight=pos_weight)

        total_loss += loss.item()
        n_batches += 1

        all_logits.append(window_logit.cpu())
        all_labels.append(label.cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    preds = (logits > 0).float()
    # Binarize soft labels for metric computation
    binary_labels = (labels >= 0.5).float()

    acc = (preds == binary_labels).float().mean().item()
    tp = ((preds == 1) & (binary_labels == 1)).sum().item()
    fp = ((preds == 1) & (binary_labels == 0)).sum().item()
    fn = ((preds == 0) & (binary_labels == 1)).sum().item()

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    return {
        "val_loss": total_loss / max(n_batches, 1),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "_logits": logits,
        "_labels": binary_labels,
    }


def find_best_threshold(
    logits: torch.Tensor,
    labels: torch.Tensor,
    low: float = 0.1,
    high: float = 0.9,
    steps: int = 81,
) -> tuple[float, dict[str, float]]:
    """Sweep probability thresholds and return the one that maximises F1."""
    probs = torch.sigmoid(logits)
    best_f1, best_thresh, best_metrics = 0.0, 0.5, {}

    for thresh in np.linspace(low, high, steps):
        preds = (probs >= thresh).float()
        tp = ((preds == 1) & (labels == 1)).sum().item()
        fp = ((preds == 1) & (labels == 0)).sum().item()
        fn = ((preds == 0) & (labels == 1)).sum().item()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)
            best_metrics = {"precision": prec, "recall": rec, "f1": f1}

    return best_thresh, best_metrics


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Train TA-GAT")
    parser.add_argument("--data-dir", type=str, default="data/synthetic")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--window-sec", type=float, default=120.0)
    parser.add_argument("--stride-sec", type=float, default=30.0)
    parser.add_argument("--target-hz", type=float, default=4.0)
    # severity_threshold removed — labels now come from per-window events
    parser.add_argument("--train-split", type=float, default=0.70)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")

    # Model hyperparameters
    parser.add_argument("--n-patches", type=int, default=8)
    parser.add_argument("--te-dim", type=int, default=16)
    parser.add_argument("--hid-dim", type=int, default=64)
    parser.add_argument("--n-gat-heads", type=int, default=4)
    parser.add_argument("--n-gat-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--include-desaturations", action="store_true",
                        help="Include SpO2 desaturation events as positive labels")
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="Mixup interpolation alpha (0 = disabled)")
    parser.add_argument("--patch-mode", type=str, default="adaptive",
                        choices=["adaptive", "fixed"],
                        help="Patching strategy: 'adaptive' (learned boundaries) or 'fixed' (even bins)")
    parser.add_argument("--gat-only", action="store_true",
                        help="Use single-axis GAT-only model (one fully-connected graph over N*P nodes, "
                             "no temporal-attention axis)")
    parser.add_argument("--native-rates", action="store_true",
                        help="Use native sampling rates: forces target_hz=1.0 (SpO2/HR/derived at 1Hz, "
                             "no 4x repeat) and subsamples actigraphy mask to its 30s native epoch grid. "
                             "Tests adaptive patching under genuine multi-rate irregularity.")
    parser.add_argument("--max-subjects", type=int, default=None,
                        help="Limit to first N subjects (useful for smoke tests on local machines).")
    parser.add_argument("--patience", type=int, default=0,
                        help="Early stopping patience (epochs without val F1 improvement). 0 = disabled.")

    args = parser.parse_args()
    if args.native_rates:
        args.target_hz = 1.0
    data_dir = Path(args.data_dir)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}")
    if args.native_rates:
        print("Native-rate mode: target_hz=1.0, actigraphy mask sparsified to 30s native epochs.")

    # --- Load data ---
    print("Loading subjects...")
    dataframes, staging_paths, meta = load_all_subjects(
        data_dir, target_hz=args.target_hz, max_subjects=args.max_subjects,
    )

    # --- Subject-level split (70/15/15) to prevent data leakage ---
    # Overlapping windows from the same subject must stay in the same split.
    n_subjects = len(dataframes)
    subject_indices = list(range(n_subjects))
    rng = np.random.RandomState(args.seed)
    rng.shuffle(subject_indices)

    n_test_subj = int(n_subjects * args.test_split)
    n_val_subj = int(n_subjects * args.val_split)
    n_train_subj = n_subjects - n_val_subj - n_test_subj

    train_idx = subject_indices[:n_train_subj]
    val_idx = subject_indices[n_train_subj:n_train_subj + n_val_subj]
    test_idx = subject_indices[n_train_subj + n_val_subj:]

    print(f"  Subjects — Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

    # Build separate datasets per split (normalization stats from train only)
    print("Building windowed datasets...")
    train_dfs = [dataframes[i] for i in train_idx]
    train_xmls = [staging_paths[i] for i in train_idx]

    train_ds = ApneaWindowDataset(
        dataframes=train_dfs, staging_paths=train_xmls,
        window_sec=args.window_sec, stride_sec=args.stride_sec,
        target_hz=args.target_hz,
        include_desaturations=args.include_desaturations,
        native_rates=args.native_rates,
    )

    # Val and test use training normalization stats (no leakage)
    val_ds = ApneaWindowDataset(
        dataframes=[dataframes[i] for i in val_idx],
        staging_paths=[staging_paths[i] for i in val_idx],
        window_sec=args.window_sec, stride_sec=args.stride_sec,
        target_hz=args.target_hz,
        include_desaturations=args.include_desaturations,
        native_rates=args.native_rates,
        norm_mean=train_ds._channel_mean,
        norm_std=train_ds._channel_std,
    )

    test_ds = ApneaWindowDataset(
        dataframes=[dataframes[i] for i in test_idx],
        staging_paths=[staging_paths[i] for i in test_idx],
        window_sec=args.window_sec, stride_sec=args.stride_sec,
        target_hz=args.target_hz,
        include_desaturations=args.include_desaturations,
        native_rates=args.native_rates,
        norm_mean=train_ds._channel_mean,
        norm_std=train_ds._channel_std,
    )

    print(f"  Windows — Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"  Train labels: {train_ds.label_counts}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    # --- Class weighting (from training set only) ---
    # Full class-ratio balancing is safe now that we initialise the classifier
    # bias to the log-prior (see below).  Without bias init, exact balancing
    # caused gradient cancellation; with the correct prior the feature
    # gradients dominate from the start.
    counts = train_ds.label_counts
    if counts[1] > 0 and counts[0] > 0:
        pos_weight = torch.tensor([math.sqrt(counts[0] / counts[1])], device=device)
    else:
        pos_weight = torch.tensor([1.0], device=device)
    print(f"  Pos weight: {pos_weight.item():.2f}")

    # --- Model ---
    TAGAT = TAGAT_GAT_ONLY if args.gat_only else TAGAT_DUAL
    print(f"  Architecture: {'GAT-only (single-axis)' if args.gat_only else 'GAT + Temporal-Attention (dual-axis)'}")
    model = TAGAT(
        n_channels=train_ds.n_channels,
        n_patches=args.n_patches,
        te_dim=args.te_dim,
        hid_dim=args.hid_dim,
        n_gat_heads=args.n_gat_heads,
        n_gat_layers=args.n_gat_layers,
        history=args.window_sec,
        dropout=args.dropout,
        patch_mode=args.patch_mode,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {n_params:,}")

    # Initialise classifier bias to the log-prior so the model starts by
    # predicting the base rate.  This means feature gradients immediately
    # focus on discrimination rather than first learning the class ratio.
    if counts[1] > 0 and counts[0] > 0:
        log_prior = math.log(counts[1] / counts[0])  # negative when class 0 dominates
        # The final Linear layer in classifier is classifier[-1]
        with torch.no_grad():
            model.classifier[-1].bias.fill_(log_prior)
        print(f"  Classifier bias init: {log_prior:.3f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-5)
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        pct_start=0.10,        # 10% warmup — reach peak lr faster to combat underfitting
        anneal_strategy="cos",
    )

    # --- Training log setup ---
    log_path = ckpt_dir / "training_log.csv"
    log_fields = [
        "epoch", "train_loss", "val_loss", "accuracy",
        "precision", "recall", "f1", "lr", "elapsed_sec",
    ]
    log_file = open(log_path, "w", newline="")
    log_writer = csv.DictWriter(log_file, fieldnames=log_fields)
    log_writer.writeheader()

    # Save run config alongside the log
    with open(ckpt_dir / "run_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # --- Training ---
    best_f1 = 0.0
    epochs_without_improvement = 0
    progress_path = ckpt_dir / "progress.txt"
    train_start = time.time()
    print(f"\nTraining for {args.epochs} epochs...")
    if args.patience > 0:
        print(f"Early stopping enabled (patience={args.patience})")
    print("-" * 70)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device,
            pos_weight=pos_weight,
            scheduler=scheduler,
            mixup_alpha=args.mixup_alpha,
        )
        val_metrics_full = evaluate(model, val_loader, device, pos_weight=pos_weight)
        # Strip internal tensors for logging — only keep scalar metrics
        val_metrics = {k: v for k, v in val_metrics_full.items() if not k.startswith("_")}

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"loss {train_metrics['loss']:.4f} | "
            f"val_loss {val_metrics['val_loss']:.4f} | "
            f"acc {val_metrics['accuracy']:.3f} | "
            f"F1 {val_metrics['f1']:.3f} | "
            f"lr {lr:.1e} | "
            f"{elapsed:.1f}s"
        )

        log_writer.writerow({
            "epoch": epoch,
            "train_loss": f"{train_metrics['loss']:.6f}",
            "val_loss": f"{val_metrics['val_loss']:.6f}",
            "accuracy": f"{val_metrics['accuracy']:.4f}",
            "precision": f"{val_metrics['precision']:.4f}",
            "recall": f"{val_metrics['recall']:.4f}",
            "f1": f"{val_metrics['f1']:.4f}",
            "lr": f"{lr:.6e}",
            "elapsed_sec": f"{elapsed:.1f}",
        })
        log_file.flush()

        # Write a quick-glance progress file (overwritten each epoch)
        total_elapsed = time.time() - train_start
        avg_per_epoch = total_elapsed / epoch
        eta_sec = avg_per_epoch * (args.epochs - epoch)
        eta_min = eta_sec / 60
        with open(progress_path, "w") as pf:
            pf.write(f"Epoch {epoch}/{args.epochs} ({100 * epoch / args.epochs:.0f}%)\n")
            pf.write(f"Train loss: {train_metrics['loss']:.4f}\n")
            pf.write(f"Val loss:   {val_metrics['val_loss']:.4f}\n")
            pf.write(f"Val F1:     {val_metrics['f1']:.4f}\n")
            pf.write(f"Val acc:    {val_metrics['accuracy']:.4f}\n")
            pf.write(f"Precision:  {val_metrics['precision']:.4f}\n")
            pf.write(f"Recall:     {val_metrics['recall']:.4f}\n")
            pf.write(f"Best F1:    {best_f1:.4f}\n")
            pf.write(f"LR:         {lr:.6e}\n")
            pf.write(f"Elapsed:    {total_elapsed / 60:.1f} min\n")
            pf.write(f"ETA:        {eta_min:.1f} min\n")

        # Save best model
        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "args": vars(args),
                "norm_mean": train_ds._channel_mean.tolist(),
                "norm_std": train_ds._channel_std.tolist(),
            }, ckpt_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch} (no F1 improvement for {args.patience} epochs)")
            break

    # Save final model
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
        "norm_mean": train_ds._channel_mean.tolist(),
        "norm_std": train_ds._channel_std.tolist(),
    }, ckpt_dir / "final_model.pt")

    # --- Test evaluation (using best model) ---
    print("-" * 70)
    print(f"Best val F1: {best_f1:.3f}")
    print(f"\nEvaluating on held-out test set...")

    best_ckpt = torch.load(ckpt_dir / "best_model.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_metrics = evaluate(model, test_loader, device, pos_weight=pos_weight)
    print(
        f"Test results (t=0.5) | "
        f"loss {test_metrics['val_loss']:.4f} | "
        f"acc {test_metrics['accuracy']:.3f} | "
        f"prec {test_metrics['precision']:.3f} | "
        f"rec {test_metrics['recall']:.3f} | "
        f"F1 {test_metrics['f1']:.3f}"
    )

    # --- Threshold tuning on validation set ---
    print(f"\nTuning classification threshold on validation set...")
    val_metrics_full = evaluate(model, val_loader, device, pos_weight=pos_weight)
    best_thresh, thresh_metrics = find_best_threshold(
        val_metrics_full["_logits"], val_metrics_full["_labels"],
    )
    print(
        f"  Best threshold: {best_thresh:.2f} | "
        f"val prec {thresh_metrics['precision']:.3f} | "
        f"val rec {thresh_metrics['recall']:.3f} | "
        f"val F1 {thresh_metrics['f1']:.3f}"
    )

    # Re-evaluate test set with tuned threshold
    test_logits = test_metrics["_logits"]
    test_labels = test_metrics["_labels"]
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= best_thresh).float()
    tp = ((test_preds == 1) & (test_labels == 1)).sum().item()
    fp = ((test_preds == 1) & (test_labels == 0)).sum().item()
    fn = ((test_preds == 0) & (test_labels == 1)).sum().item()
    t_prec = tp / max(tp + fp, 1)
    t_rec = tp / max(tp + fn, 1)
    t_f1 = 2 * t_prec * t_rec / max(t_prec + t_rec, 1e-8)
    t_acc = (test_preds == test_labels).float().mean().item()

    tn = ((test_preds == 0) & (test_labels == 0)).sum().item()

    print(
        f"Test results (t={best_thresh:.2f}) | "
        f"acc {t_acc:.3f} | "
        f"prec {t_prec:.3f} | "
        f"rec {t_rec:.3f} | "
        f"F1 {t_f1:.3f}"
    )

    # --- Confusion matrix ---
    print(f"\n  Confusion Matrix (threshold={best_thresh:.2f}):")
    print(f"  {'':>18s} Predicted Neg  Predicted Pos")
    print(f"  {'Actual Neg':>18s} {tn:>12.0f}  {fp:>12.0f}")
    print(f"  {'Actual Pos':>18s} {fn:>12.0f}  {tp:>12.0f}")

    # Save confusion matrix plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cm = np.array([[tn, fp], [fn, tp]])
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix (t={best_thresh:.2f}, F1={t_f1:.3f})")
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", color=color, fontsize=14)
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        cm_path = ckpt_dir / "confusion_matrix.png"
        fig.savefig(str(cm_path), dpi=150)
        plt.close(fig)
        print(f"  Confusion matrix plot saved to {cm_path}")
    except ImportError:
        print("  (matplotlib not available — skipping confusion matrix plot)")

    # Save test metrics into the checkpoint
    best_ckpt["test_metrics"] = {
        k: v for k, v in test_metrics.items() if not k.startswith("_")
    }
    best_ckpt["tuned_threshold"] = best_thresh
    best_ckpt["test_metrics_tuned"] = {
        "threshold": best_thresh,
        "accuracy": t_acc,
        "precision": t_prec,
        "recall": t_rec,
        "f1": t_f1,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    torch.save(best_ckpt, ckpt_dir / "best_model.pt")

    log_file.close()

    print("-" * 70)
    print(f"Checkpoints saved to {ckpt_dir}")
    print(f"Training log saved to {log_path}")


if __name__ == "__main__":
    main()
