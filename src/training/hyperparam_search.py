"""Random hyperparameter search for TA-GAT.

Samples N random configurations, trains each for a fixed number of epochs,
and reports the best configuration by validation F1.

Usage
-----
::

    python3 -m src.training.hyperparam_search --data-dir data/synthetic --n-trials 20 --epochs-per-trial 15
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models import TAGAT as TAGAT_DUAL
from src.models.tagat_noComment import TAGAT as TAGAT_GAT_ONLY
from src.training.train import load_all_subjects, train_one_epoch, evaluate
from src.training.dataset import ApneaWindowDataset
from torch.utils.data import DataLoader


# ------------------------------------------------------------------ #
# Search space                                                         #
# ------------------------------------------------------------------ #

def sample_config(rng: random.Random) -> dict:
    """Sample one random hyperparameter configuration."""
    hid_dim = rng.choice([32, 64, 128])
    return {
        "lr": 10 ** rng.uniform(-4, -2.5),
        "hid_dim": hid_dim,
        "te_dim": rng.choice([8, 16, 32]),
        "n_patches": rng.choice([4, 8, 12, 16]),
        "n_gat_heads": rng.choice([2, 4]),
        "n_gat_layers": rng.choice([1, 2, 3]),
        "dropout": rng.uniform(0.05, 0.3),
        "batch_size": rng.choice([16, 32, 64]),
        "weight_decay": 10 ** rng.uniform(-5, -3),
    }


# ------------------------------------------------------------------ #
# Single trial                                                         #
# ------------------------------------------------------------------ #

def run_trial(
    config: dict,
    train_ds: ApneaWindowDataset,
    val_ds: ApneaWindowDataset,
    device: torch.device,
    epochs: int,
    window_sec: float,
    patch_mode: str = "adaptive",
    patience: int = 0,
    gat_only: bool = False,
) -> dict:
    """Train one configuration and return validation metrics."""
    train_loader = DataLoader(
        train_ds, batch_size=config["batch_size"], shuffle=True,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=config["batch_size"], shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    counts = train_ds.label_counts
    if counts[1] > 0 and counts[0] > 0:
        pos_weight = torch.tensor([math.sqrt(counts[0] / counts[1])], device=device)
    else:
        pos_weight = torch.tensor([1.0], device=device)

    TAGAT = TAGAT_GAT_ONLY if gat_only else TAGAT_DUAL
    model = TAGAT(
        n_channels=train_ds.n_channels,
        n_patches=config["n_patches"],
        te_dim=config["te_dim"],
        hid_dim=config["hid_dim"],
        n_gat_heads=config["n_gat_heads"],
        n_gat_layers=config["n_gat_layers"],
        history=window_sec,
        dropout=config["dropout"],
        patch_mode=patch_mode,
    ).to(device)

    # Bias init
    if counts[1] > 0 and counts[0] > 0:
        log_prior = math.log(counts[1] / counts[0])
        with torch.no_grad():
            model.classifier[-1].bias.fill_(log_prior)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config["lr"],
        steps_per_epoch=len(train_loader),
        epochs=epochs,
        pct_start=0.3,
        anneal_strategy="cos",
    )

    best_f1 = 0.0
    best_metrics = {}
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_one_epoch(model, train_loader, optimizer, device, pos_weight, scheduler)
        val_metrics = evaluate(model, val_loader, device, pos_weight)

        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            best_metrics = val_metrics.copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            break

    return best_metrics


# ------------------------------------------------------------------ #
# Main                                                                 #
# ------------------------------------------------------------------ #

def main():
    parser = argparse.ArgumentParser(description="Random hyperparameter search for TA-GAT")
    parser.add_argument("--data-dir", type=str, default="data/synthetic")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--epochs-per-trial", type=int, default=15)
    parser.add_argument("--window-sec", type=float, default=120.0)
    parser.add_argument("--stride-sec", type=float, default=30.0)
    parser.add_argument("--target-hz", type=float, default=4.0)
    parser.add_argument("--train-split", type=float, default=0.70)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="hyperparam_results.json")
    parser.add_argument("--patch-mode", type=str, default="adaptive",
                        choices=["adaptive", "fixed"],
                        help="Patching strategy: 'adaptive' or 'fixed'")
    parser.add_argument("--patience", type=int, default=5,
                        help="Early stopping patience per trial (0 = disabled)")
    parser.add_argument("--gat-only", action="store_true",
                        help="Use single-axis GAT-only model (fully-connected over N*P nodes)")
    parser.add_argument("--native-rates", action="store_true",
                        help="Force target_hz=1.0 and sparsify actigraphy mask to its 30s native epoch grid.")
    args = parser.parse_args()
    if args.native_rates:
        args.target_hz = 1.0

    data_dir = Path(args.data_dir)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Device: {device}")

    # --- Load data once ---
    print("Loading subjects...")
    dataframes, staging_paths, meta = load_all_subjects(data_dir, target_hz=args.target_hz)

    n_subjects = len(dataframes)
    subject_indices = list(range(n_subjects))
    np_rng = np.random.RandomState(args.seed)
    np_rng.shuffle(subject_indices)

    n_val = int(n_subjects * args.val_split)
    n_train = int(n_subjects * args.train_split)

    train_idx = subject_indices[:n_train]
    val_idx = subject_indices[n_train:n_train + n_val]

    print(f"  Subjects — Train: {len(train_idx)}, Val: {len(val_idx)}")

    train_ds = ApneaWindowDataset(
        dataframes=[dataframes[i] for i in train_idx],
        staging_paths=[staging_paths[i] for i in train_idx],
        window_sec=args.window_sec, stride_sec=args.stride_sec,
        target_hz=args.target_hz,
        native_rates=args.native_rates,
    )
    val_ds = ApneaWindowDataset(
        dataframes=[dataframes[i] for i in val_idx],
        staging_paths=[staging_paths[i] for i in val_idx],
        window_sec=args.window_sec, stride_sec=args.stride_sec,
        target_hz=args.target_hz,
        norm_mean=train_ds._channel_mean,
        norm_std=train_ds._channel_std,
        native_rates=args.native_rates,
    )

    print(f"  Windows — Train: {len(train_ds)}, Val: {len(val_ds)}")

    # --- Run trials ---
    results = []
    best_f1 = 0.0
    best_config = None

    print(f"\nRunning {args.n_trials} random trials, {args.epochs_per_trial} epochs each...")
    print("=" * 70)

    for trial in range(1, args.n_trials + 1):
        config = sample_config(rng)
        print(f"\nTrial {trial}/{args.n_trials}")
        print(f"  Config: lr={config['lr']:.1e} hid={config['hid_dim']} te={config['te_dim']} "
              f"patches={config['n_patches']} heads={config['n_gat_heads']} "
              f"layers={config['n_gat_layers']} drop={config['dropout']:.2f} "
              f"bs={config['batch_size']} wd={config['weight_decay']:.1e}")

        t0 = time.time()
        try:
            metrics = run_trial(
                config, train_ds, val_ds, device,
                epochs=args.epochs_per_trial,
                window_sec=args.window_sec,
                patch_mode=args.patch_mode,
                patience=args.patience,
                gat_only=args.gat_only,
            )
        except Exception as e:
            print(f"  FAILED: {e}")
            metrics = {"f1": 0.0, "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "error": str(e)}

        elapsed = time.time() - t0
        f1 = metrics.get("f1", 0.0)
        print(f"  Result: F1={f1:.3f} acc={metrics.get('accuracy', 0):.3f} "
              f"prec={metrics.get('precision', 0):.3f} rec={metrics.get('recall', 0):.3f} "
              f"({elapsed:.0f}s)")

        results.append({"trial": trial, "config": config, "metrics": metrics})

        if f1 > best_f1:
            best_f1 = f1
            best_config = config
            print(f"  *** New best F1: {best_f1:.3f} ***")

    # --- Report ---
    print("\n" + "=" * 70)
    print(f"Best F1: {best_f1:.3f}")
    print(f"Best config: {best_config}")

    with open(args.output, "w") as f:
        json.dump({"best_config": best_config, "best_f1": best_f1, "all_trials": results}, f, indent=2)

    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
