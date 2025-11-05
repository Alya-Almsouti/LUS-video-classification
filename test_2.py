#!/usr/bin/env python3
import os
import argparse
import json
from datetime import datetime
import re 

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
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

# --- your modules ---
from dataset import GroupedVideoDataset, collate_videos
from models.model_vit import HicoTransfromer
from models.model import Hico1DCNN
from models.model_vit_radon import HicoTransfromerRadon

from tqdm import tqdm

def build_transforms(img_size: int):
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
            T.ToTensor(),
            T.Normalize(
                mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
                std=torch.tensor(IMAGENET_DEFAULT_STD),
            ),
        ]
    )
def make_model(cfg, device):
    # Fill sensible defaults if missing
    backbone = cfg.get("backbone", "hico")
    add_new_dropout_layer = cfg.get("add_new_dropout_layer", True)
    p_proj = cfg.get("p_proj_dropout", 0.5)
    p_cat = cfg.get("p_cat_dropout", 0.5)
    use_separate_transformer = cfg.get("use_separate_transformer", True)

    if cfg["model"] == "transformer":
        model = HicoTransfromer(
            state_dict_path=cfg["state_dict_path"],
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            freeze_image_encoder=cfg["freeze_backbone"],
            backbone=backbone,
            add_new_dropout_layer=add_new_dropout_layer,
            p_proj=p_proj,
            p_cat=p_cat,
        )
    elif cfg["model"] == "transformer_with_radon":
        model = HicoTransfromerRadon(
            state_dict_path=cfg["state_dict_path"],
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            freeze_image_encoder=cfg["freeze_backbone"],
            backbone=backbone,
            add_new_dropout_layer=add_new_dropout_layer,
            p_proj=p_proj,
            p_cat=p_cat,
            use_separate_transformer=use_separate_transformer,
            radon_type=cfg.get("add_radon", False),
        )
    else:
        model = Hico1DCNN(
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            freeze_image_encoder=cfg["freeze_backbone"],
        )
    model.to(device)
    return model

class MultiSampleWrapper(torch.utils.data.Dataset):
    # change to make it accepts radon
    def __init__(self, dataset, K):
        self.dataset = dataset
        self.K = K
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        # your dataset returns: (video, something, label, attn)
        samples = [self.dataset[idx] for _ in range(self.K)]
        vids, labels,ids = zip(*samples)
        return torch.stack(vids), labels[0], ids[0]

@torch.no_grad()
def evaluate_fold(cfgb, cfgc, fold, exp_dir_bline, exp_dir_cons,set_used = "val", multiple_passes=False, K=7):
    """
    Evaluate best.pt from fold_{fold} on the VAL set of that same fold (as in training).
    Saves artifacts into exp_dir/test_results/fold_{fold}/
    Returns a dict of metrics.
    """
    device = torch.device(cfgb["device"])
    img_size = cfgb["img_size"]
    num_classes = 4
    max_len = cfgb["max_len"]
    add_radon = cfgb.get("add_radon", False)

    # --- where to save ---
    out_dir = os.path.join('hierarchical_results', f"{set_used}_results", f"fold_{fold}")
    if multiple_passes:
        out_dir = os.path.join(out_dir, f"k_{K}")
    os.makedirs(out_dir, exist_ok=True)

    # --- data split: read the same CSVs used in training ---
    splits_dir = '/l/users/alya.almsouti/Ultrasound/4_Classes'
    frames_root = '/l/users/alya.almsouti/Ultrasound/Lung_Database_Frames'
    csv_splits = pd.read_csv(os.path.join(splits_dir, "splits.csv"))
    labels_df = pd.read_csv(os.path.join(splits_dir, "data_patient_zone_with_labels.csv"))

    # VAL ids for this fold
    if set_used == "val":
        ids = csv_splits[csv_splits["split"] == fold]["Patient_ID"].tolist()
    else:
        ids = csv_splits[csv_splits["split"] != fold]["Patient_ID"].tolist()

    # --- dataset/loader mirroring training signature ---
    test_tf = build_transforms(img_size)
    test_set = GroupedVideoDataset(
        frames_root,
        ids,
        labels_df,
        max_len,
        num_classes,
        add_radon,
        transform=test_tf,
    )
    if multiple_passes:
        test_set_k = MultiSampleWrapper(test_set, K)
        test_loader = torch.utils.data.DataLoader(
            test_set_k,
            batch_size=1,
            shuffle=False,
            num_workers=cfg.get("num_workers", 2),
            pin_memory=True,
            drop_last=False,
        )
    else:
        test_loader = DataLoader(
            test_set,
            batch_size=cfgb.get("batch_size", 2),
            shuffle=False,
            num_workers=cfgb.get("num_workers", 2),
            collate_fn=collate_videos,
            pin_memory=True,
            drop_last=False,
        )

    # --- build & load model ---
    modelb = make_model(cfgb, device)
    modelc = make_model(cfgc, device)
    ckpt_pathb = os.path.join(exp_dir_bline, f"fold_{fold}", "best.pt")
    ckpt_pathc = os.path.join(exp_dir_cons, f"fold_{fold}", "best.pt")
    # print("CKPT:: ", ckpt_path)
    # if not os.path.isfile(ckpt_path):
        # raise FileNotFoundError(f"[fold {fold}] best.pt not found: {ckpt_path}")

    ckptb = torch.load(ckpt_pathb, map_location=device)
    missing, unexpected = modelb.load_state_dict(ckptb["model_state"], strict=False)

    ckptc = torch.load(ckpt_pathc, map_location=device)
    missing, unexpected = modelc.load_state_dict(ckptc["model_state"], strict=False)
    if missing:
        print(f"[Warn][fold {fold}] Missing keys: {missing}")
    if unexpected:
        print(f"[Warn][fold {fold}] Unexpected keys: {unexpected}")

    # --- inference ---
    modelb.eval()
    modelc.eval()
    
    all_preds, all_labels = [], []

    if multiple_passes:
        num_predictions = []
        completely_correct, majority_correct, minority_correct, completely_incorrect = [], [], [], []

    for batch in tqdm(test_loader, desc=f"Fold {fold}"):
        if multiple_passes:
            images = batch[0].to(device, non_blocking=True).squeeze(0)  # [K, T, C, H, W]
            labels = batch[1].to(device, non_blocking=True)
            ids = batch[2]

            attn_mask = torch.ones(
                images.size(0), images.size(1), dtype=torch.long, device=device
            )
            if add_radon:
                radon_values = batch[-1].to(device, non_blocking=True)
                logits = model(images, radon_values, attn_mask)
            else:
                logits = model(images, attn_mask)

            preds_all = logits.argmax(dim=1)  # [K]
            pred = torch.bincount(preds_all).argmax()
            unique_preds = torch.unique(preds_all)
            num_unique = unique_preds.numel()
            num_predictions.append(num_unique)

            row = [ids, int(pred.item()), int(labels.item())]
            if pred == labels:
                if num_unique == 1:
                    completely_correct.append(row)
                else:
                    majority_correct.append(row)
            else:
                if (labels.item() in unique_preds.cpu().tolist()):
                    minority_correct.append(row)
                else:
                    completely_incorrect.append(row)

            all_preds.append(int(pred.item()))
            all_labels.append(int(labels.item()))
        else:
            images = batch[0].to(device, non_blocking=True)
            labels = batch[2].to(device, non_blocking=True)
            attn_mask = batch[3].to(device, non_blocking=True)
            if add_radon:
                radon_values = batch[-1].to(device, non_blocking=True)
                logits = model(images, radon_values, attn_mask)
            else:
                logitsb = modelb(images, attn_mask)
                logitsc = modelc(images, attn_mask)

            predsb = logitsb.argmax(dim=1)
            predsc = logitsc.argmax(dim=1)
            
            preds = torch.full_like(predsb, -1)
            preds[(predsb == 0) & (predsc == 0)] = 0
            preds[(predsb == 1) & (predsc == 0)] = 1
            preds[(predsb == 0) & (predsc == 1)] = 2
            preds[(predsb == 1) & (predsc == 1)] = 3
            print('predsb:', predsb)
            print('predsc:', predsc)
            print('preds:', preds)
            print('labels: ', labels)
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # --- metrics ---
    acc = accuracy_score(all_labels, all_preds)
    bacc = balanced_accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    cls_report = classification_report(all_labels, all_preds, digits=4, zero_division=0)

    labels_order = list(range(num_classes))
    cm = confusion_matrix(all_labels, all_preds, labels=labels_order)
    sums = cm.sum(axis=1, keepdims=True)
    norm_cm = cm / np.maximum(sums, 1)

    # --- plots ---
    plt.figure(figsize=(8, 8))
    im = plt.imshow(norm_cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Fold {fold} [{set_used}] - Normalized Confusion Matrix")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    for i in range(num_classes):
        for j in range(num_classes):
            val = norm_cm[i, j]
            plt.text(j, i, f"{val:.2f}", ha="center", va="center", color="black", fontsize=12, fontweight="bold")
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, tick_marks, rotation=45, ha="right"); plt.yticks(tick_marks, tick_marks)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix_normalized.png"), dpi=200)
    plt.close()

    plt.figure(figsize=(8, 8))
    im = plt.imshow(cm, interpolation="nearest")
    plt.title(f"Fold {fold} [{set_used}] - Confusion Matrix")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, tick_marks, rotation=45, ha="right"); plt.yticks(tick_marks, tick_marks)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    np.save(os.path.join(out_dir, "confusion_matrix.npy"), cm)

    # --- write metrics.txt ---
    metrics_txt = os.path.join(out_dir, "metrics.txt")
    with open(metrics_txt, "w") as f:
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Fold: {fold}\n")
        f.write(f"Set: {set_used}\n")
        # f.write(f"Checkpoint: {os.path.join(exp_dir, f'fold_{fold}', 'best.pt')}\n")
        f.write(f"Samples: {len(all_labels)}\n\n")
        f.write("Overall Metrics:\n")
        f.write(f"- Accuracy:           {acc:.6f}\n")
        f.write(f"- Balanced Accuracy:  {bacc:.6f}\n")
        f.write(f"- F1 (macro):         {f1_macro:.6f}\n")
        f.write(f"- F1 (weighted):      {f1_weighted:.6f}\n\n")
        if multiple_passes:
            f.write(f"- K: {K}\n")
            f.write(f"- NOTE: multi-pass radon not stacked by default.\n")
        f.write("Classification Report:\n")
        f.write(cls_report + "\n")

    if multiple_passes:
        data = {
            "completely_correct": completely_correct,
            "majority_correct": majority_correct,
            "minority_correct": minority_correct,
            "completely_incorrect": completely_incorrect,
        }
        with open(os.path.join(out_dir, "results.json"), "w") as f:
            json.dump(data, f, indent=4)

    return {
        "fold": fold, "set": set_used,
        "accuracy": float(acc), "balanced_accuracy": float(bacc),
        "f1_macro": float(f1_macro), "f1_weighted": float(f1_weighted),
        "n_samples": int(len(all_labels)),
    }

def main():
    parser = argparse.ArgumentParser(description="Cross-fold evaluation (train or val set)")
    parser.add_argument("--exp_dir_bline", required=True, type=str,
                        help="Experiment directory containing config.json and fold_*/best.pt")
    parser.add_argument("--exp_dir_cons", required=True, type=str,
                        help="Experiment directory containing config.json and fold_*/best.pt")
    parser.add_argument("--set", choices=["train","val"], default="val",
                        help="Which split of each fold to evaluate")
    parser.add_argument("--multiple_passes", type=lambda x: str(x).lower() in {"1","true","yes"}, default=False)
    parser.add_argument("--K", type=int, default=7, help="Number of stochastic passes when --multiple_passes is true")
    args = parser.parse_args()

    exp_dir_bline = args.exp_dir_bline
    exp_dir_cons = args.exp_dir_cons
    config_path_b = os.path.join(exp_dir_bline, "config.json")
    config_path_c = os.path.join(exp_dir_cons, "config.json")
    if not os.path.isfile(config_path_b):
        raise FileNotFoundError(f"config.json not found in {exp_dir}")
    with open(config_path_b, "r") as f:
        cfgb = json.load(f)
    with open(config_path_c, "r") as f:
        cfgc = json.load(f)

    cfgb["device"] = cfgb.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    cfgc["device"] = cfgc.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(cfgb)
    n_splits = int(cfgb.get("n_splits", 5))
    print('inhere only 1 fold i want')
    per_fold = []
    for fold in range(4):
        if not os.path.isfile(os.path.join(exp_dir_bline, f"fold_{fold}", "best.pt")):
            print(f"[Skip] fold_{fold}: best.pt not found.")
            continue
        m = evaluate_fold(cfgb,cfgc, fold, exp_dir_bline,exp_dir_cons,
                          set_used=args.set,
                          multiple_passes=args.multiple_passes, K=args.K)
        per_fold.append(m)

    if not per_fold:
        raise RuntimeError("No folds were evaluated (missing fold_* checkpoints?).")

    df = pd.DataFrame(per_fold)
    # summarize per set
    sub = df[df["set"] == args.set]
    summary = {
        "per_fold": sub.to_dict(orient="records"),
        "summary": {
            "accuracy": {"mean": float(sub["accuracy"].mean()), "std": float(sub["accuracy"].std(ddof=0))},
            "balanced_accuracy": {"mean": float(sub["balanced_accuracy"].mean()), "std": float(sub["balanced_accuracy"].std(ddof=0))},
            "f1_macro": {"mean": float(sub["f1_macro"].mean()), "std": float(sub["f1_macro"].std(ddof=0))},
            "f1_weighted": {"mean": float(sub["f1_weighted"].mean()), "std": float(sub["f1_weighted"].std(ddof=0))},
            "n_folds": int(len(sub)),
            "set": args.set,
        }
    }

    # out_root = os.path.join(exp_dir, f"{args.set}_results")
    out_root = os.path.join('hierarchical_results', f"{args.set}_results")
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=4)
    sub.to_csv(os.path.join(out_root, "summary.csv"), index=False)

    print("\n=== Cross-fold summary [{}] ===".format(args.set))
    print(sub.to_string(index=False))
    print("\nAverages:")
    for k, v in summary["summary"].items():
        if k in {"n_folds","set"}: continue
        print(f"{k:>18}: {v['mean']:.4f} ± {v['std']:.4f}")
    print(f"\nSaved to: {out_root}")


if __name__ == "__main__":
    main()