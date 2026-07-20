#!/usr/bin/env python3
"""
Evaluation script for LUS video classification.

Two modes:

  1. Cross-fold (default) — evaluates every fold's best.pt and writes a
     summary across all folds:

       python testing/test_cv.py --exp_dir /path/to/<exp_name>

  2. Single-fold — evaluates only one fold's best.pt:

       python testing/test_cv.py --exp_dir /path/to/<exp_name> --fold 0

Common arguments:
    --exp_dir   Experiment directory containing config.json and fold_*/best.pt.
    --fold      If given, evaluate only that fold (0-indexed). Omit for all folds.
    --set       Split to evaluate: "val" (default) or "train".
    --device    Override device, e.g. "cpu" or "cuda:1".

Outputs (written under <exp_dir>/<set>_results/):
    fold_N/predictions_fold_N.csv   — per-sample predictions
    fold_N/metrics.txt              — accuracy, balanced-accuracy, F1, report
    fold_N/confusion_matrix_norm.png
    fold_N/confusion_matrix.npy
    summary.json                    — mean ± std across all evaluated folds
    summary.csv
"""
import os
import sys
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
)
import matplotlib.pyplot as plt
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from tqdm import tqdm

# Allow running from repo root or from testing/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from video_datasets.dataset import GroupedVideoDataset, collate_videos
from models.model_baseline import Baseline


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def build_val_transforms(img_size: int) -> T.Compose:
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(
            mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
            std=torch.tensor(IMAGENET_DEFAULT_STD),
        ),
    ])


def build_model(cfg: dict, device: torch.device) -> Baseline:
    model = Baseline(
        num_classes=cfg["num_classes"],
        backbone=cfg["backbone"],
        video_aggregator=cfg["video_aggregator"],
        hierarchical=cfg.get("hierarchical", None),
    )
    model.to(device)
    return model


def load_checkpoint(model: Baseline, ckpt_path: str, device: torch.device) -> None:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if missing:
        print(f"  [Warn] Missing keys: {missing}")
    if unexpected:
        print(f"  [Warn] Unexpected keys: {unexpected}")


def save_confusion_matrix_plot(cm_norm, out_path: str, num_classes: int, title: str) -> None:
    plt.figure(figsize=(8, 8))
    im = plt.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=13)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    thresh = cm_norm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            plt.text(j, i, f"{val:.2f}", ha="center", va="center",
                     color="white" if val > thresh else "black",
                     fontsize=11, fontweight="bold")
    ticks = np.arange(num_classes)
    plt.xticks(ticks, ticks, rotation=45, ha="right")
    plt.yticks(ticks, ticks)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Core evaluation for a single fold
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_fold(cfg: dict, fold: int, exp_dir: str, set_used: str = "val") -> dict:
    """
    Run inference for one fold and save artifacts.
    Returns a dict of scalar metrics.
    """
    device = torch.device(cfg["device"])
    num_classes = cfg["num_classes"]

    out_dir = os.path.join(exp_dir, f"{set_used}_results", f"fold_{fold}")
    os.makedirs(out_dir, exist_ok=True)

    # --- data ---
    csv_splits = pd.read_csv(os.path.join(cfg["splits_dir"], "splits.csv"))
    labels_df  = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))

    if set_used == "val":
        patient_ids = csv_splits[csv_splits["split"] == fold]["Patient_ID"].tolist()
    else:
        patient_ids = csv_splits[csv_splits["split"] != fold]["Patient_ID"].tolist()

    tf = build_val_transforms(cfg["img_size"])
    dataset = GroupedVideoDataset(
        root_dir=cfg["frames_root"],
        patients_list=patient_ids,
        labels_df=labels_df,
        max_len=cfg["max_len"],
        num_classes=num_classes,
        transform=tf,
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg.get("batch_size", 2),
        shuffle=False,
        num_workers=cfg.get("num_workers", 2),
        collate_fn=collate_videos,
        pin_memory=True,
        drop_last=False,
    )

    # --- model + checkpoint ---
    model = build_model(cfg, device)
    ckpt_path = os.path.join(exp_dir, f"fold_{fold}", "best.pt")
    print(f"  Loading: {ckpt_path}")
    load_checkpoint(model, ckpt_path, device)
    model.eval()

    # --- inference ---
    all_preds, all_labels, all_ids = [], [], []
    is_hierarchical = cfg.get("hierarchical") is not None

    for batch in tqdm(loader, desc=f"Fold {fold} [{set_used}]", leave=False):
        images    = batch[0].to(device, non_blocking=True)
        labels    = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)
        ids       = batch[4]

        out = model(images, attn_mask)

        if is_hierarchical:
            logits_binary, logits_subtype = out
            pred_binary  = logits_binary.argmax(dim=1)
            pred_subtype = logits_subtype.argmax(dim=1)
            preds = torch.where(
                pred_binary == 0,
                torch.zeros_like(pred_binary),
                pred_subtype + 1,
            )
        else:
            preds = out.argmax(dim=1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_ids.extend(ids)

    # --- save predictions CSV ---
    pd.DataFrame({
        "patient_zone_id": all_ids,
        "label":           all_labels,
        "prediction":      all_preds,
    }).to_csv(os.path.join(out_dir, f"predictions_fold_{fold}.csv"), index=False)

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # --- metrics ---
    acc         = accuracy_score(all_labels, all_preds)
    bacc        = balanced_accuracy_score(all_labels, all_preds)
    f1_macro    = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    report      = classification_report(all_labels, all_preds, digits=4, zero_division=0)

    cm      = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    # --- plots ---
    save_confusion_matrix_plot(
        cm_norm,
        os.path.join(out_dir, "confusion_matrix_norm.png"),
        num_classes,
        title=f"Fold {fold} [{set_used}] – Normalized Confusion Matrix",
    )
    np.save(os.path.join(out_dir, "confusion_matrix.npy"), cm)

    # --- metrics.txt ---
    with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
        f.write(f"Timestamp:  {datetime.now().isoformat()}\n")
        f.write(f"Fold:       {fold}\n")
        f.write(f"Set:        {set_used}\n")
        f.write(f"Checkpoint: {ckpt_path}\n")
        f.write(f"Samples:    {len(all_labels)}\n\n")
        f.write("Overall Metrics:\n")
        f.write(f"  Accuracy:           {acc:.6f}\n")
        f.write(f"  Balanced Accuracy:  {bacc:.6f}\n")
        f.write(f"  F1 (macro):         {f1_macro:.6f}\n")
        f.write(f"  F1 (weighted):      {f1_weighted:.6f}\n\n")
        f.write("Classification Report:\n")
        f.write(report + "\n")

    print(f"  → F1-macro={f1_macro:.4f}  Bal-Acc={bacc:.4f}  n={len(all_labels)}")

    return {
        "fold":              fold,
        "set":               set_used,
        "accuracy":          float(acc),
        "balanced_accuracy": float(bacc),
        "f1_macro":          float(f1_macro),
        "f1_weighted":       float(f1_weighted),
        "n_samples":         int(len(all_labels)),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LUS model checkpoints (single fold or all folds)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--exp_dir", required=True,
        help="Experiment directory containing config.json and fold_*/best.pt",
    )
    parser.add_argument(
        "--fold", type=int, default=None,
        help="Evaluate a single fold (0-indexed). Omit to evaluate all folds.",
    )
    parser.add_argument(
        "--set", choices=["val", "train"], default="val",
        help="Split to evaluate (default: val)",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Override device, e.g. 'cpu' or 'cuda:1'",
    )
    args = parser.parse_args()

    # --- load config ---
    config_path = os.path.join(args.exp_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"config.json not found in {args.exp_dir}")

    with open(config_path) as f:
        cfg = json.load(f)

    if args.device:
        cfg["device"] = args.device
    elif "device" not in cfg:
        cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    # --- which folds to run ---
    if args.fold is not None:
        folds_to_run = [args.fold]
    else:
        folds_to_run = list(range(int(cfg.get("n_splits", 5))))

    print(f"Evaluating fold(s) {folds_to_run} [{args.set}]  from: {args.exp_dir}")

    # --- run ---
    per_fold = []
    for fold in folds_to_run:
        ckpt = os.path.join(args.exp_dir, f"fold_{fold}", "best.pt")
        if not os.path.isfile(ckpt):
            print(f"[Skip] fold_{fold}: best.pt not found.")
            continue
        metrics = evaluate_fold(cfg, fold, args.exp_dir, set_used=args.set)
        per_fold.append(metrics)

    if not per_fold:
        raise RuntimeError("No folds were evaluated — are the fold_*/best.pt checkpoints present?")

    # --- summary ---
    df = pd.DataFrame(per_fold)
    summary = {
        "per_fold": df.to_dict(orient="records"),
        "summary": {
            "accuracy":          {"mean": float(df["accuracy"].mean()),          "std": float(df["accuracy"].std(ddof=0))},
            "balanced_accuracy": {"mean": float(df["balanced_accuracy"].mean()), "std": float(df["balanced_accuracy"].std(ddof=0))},
            "f1_macro":          {"mean": float(df["f1_macro"].mean()),          "std": float(df["f1_macro"].std(ddof=0))},
            "f1_weighted":       {"mean": float(df["f1_weighted"].mean()),       "std": float(df["f1_weighted"].std(ddof=0))},
            "n_folds":           len(per_fold),
            "set":               args.set,
        },
    }

    out_root = os.path.join(args.exp_dir, f"{args.set}_results")
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=4)
    df.to_csv(os.path.join(out_root, "summary.csv"), index=False)

    print(f"\n=== Summary [{args.set}] ===")
    print(df[["fold", "accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "n_samples"]].to_string(index=False))
    print()
    for k in ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"):
        v = summary["summary"][k]
        print(f"  {k:>20}: {v['mean']:.4f} ± {v['std']:.4f}")
    print(f"\nSaved to: {out_root}")


if __name__ == "__main__":
    main()
