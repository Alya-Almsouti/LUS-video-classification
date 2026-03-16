# script for calibration metrics starting from exp_dir

import os
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
import torchvision.transforms.v2 as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from sklearn.calibration import calibration_curve
from tqdm import tqdm

from video_datasets.dataset import GroupedVideoDataset, collate_videos
from models.model_baseline import Baseline
from models.autoencoder_downstream import DAE_Downstream

is_baseline = False
# EXP_DIR = "/l/users/alya.almsouti/checkpoints/baselines_vit_small_transformer_2"
EXP_DIR = "/l/users/alya.almsouti/checkpoints/multitask_withmaskloss_20260227_115255"
if EXP_DIR.split('/')[-1].split('_')[0] == 'baselines':
    is_baseline = True
print('is baseline', is_baseline)
OUT_DIR = os.path.join(EXP_DIR, "calibration_outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def load_config(exp_dir):
    with open(os.path.join(exp_dir, "config.json")) as f:
        return json.load(f)


def get_val_transforms(cfg):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(
            mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
            std=torch.tensor(IMAGENET_DEFAULT_STD),
        ),
    ])


def build_loader(cfg, fold, labels_df, splits_df, transforms):
    val_ids = splits_df[splits_df["split"] == fold]["Patient_ID"].tolist()

    val_set = GroupedVideoDataset(
        cfg["frames_root"],
        val_ids,
        labels_df,
        cfg["max_len"],
        cfg["num_classes"],
        transform=transforms,
    )

    return DataLoader(
        val_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        collate_fn=collate_videos,
        pin_memory=True,
        drop_last=False,
    )


def load_model(cfg, ckpt_path, device):
    if is_baseline:
        model = Baseline(
            num_classes=cfg["num_classes"],
            backbone=cfg["backbone"],
            video_aggregator=cfg["video_aggregator"],
            hierarchical=cfg.get("hierarchical", None),
        )
    else:
        model  = DAE_Downstream(encoder_model_cfg=cfg["model_cfg"],
                                embedding_dim=cfg["embedding_dim"],
                                num_classes=cfg["num_classes"],
                                img_size=cfg["img_size"],
                                freeze_backbone=cfg["freeze_backbone"],
                                patch_agg=cfg["patch_aggregation"])
    ckpt = torch.load(ckpt_path, map_location=device, weights_only = True)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def infer_fold(model, loader, device):
    all_probs = []
    all_labels = []
    all_preds = []

    for batch in tqdm(loader, leave=False):
        images = batch[0].to(device)
        labels = batch[2].to(device)
        attn_mask = batch[3].to(device)
        
        logits = model(images, attn_mask)
        if not is_baseline:
            logits = logits[1]
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)   # (N, C)
    all_labels = np.concatenate(all_labels, axis=0) # (N,)
    all_preds = np.concatenate(all_preds, axis=0)   # (N,)
    return all_probs, all_labels, all_preds


def main():
    cfg = load_config(EXP_DIR)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    labels_csv = os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv")
    splits_csv = os.path.join(cfg["splits_dir"], "splits.csv")

    labels_df = pd.read_csv(labels_csv)
    splits_df = pd.read_csv(splits_csv)

    transforms = get_val_transforms(cfg)

    all_probs = []
    all_labels = []
    all_preds = []
    all_folds = []

    for fold in range(cfg["n_splits"]):
        cache_path = os.path.join(OUT_DIR, f"fold_{fold}_multiclass_outputs.npz")

        if os.path.exists(cache_path):
            print(f"Loading cached fold {fold}")
            data = np.load(cache_path)
            fold_probs = data["probs"]
            fold_labels = data["labels"]
            fold_preds = data["preds"]
        else:
            print(f"Processing fold {fold}")
            ckpt_path = os.path.join(EXP_DIR, f"fold_{fold}", "best.pt")
            loader = build_loader(cfg, fold, labels_df, splits_df, transforms)
            model = load_model(cfg, ckpt_path, device)
            fold_probs, fold_labels, fold_preds = infer_fold(model, loader, device)

            np.savez(
                cache_path,
                probs=fold_probs,
                labels=fold_labels,
                preds=fold_preds,
            )

        all_probs.append(fold_probs)
        all_labels.append(fold_labels)
        all_preds.append(fold_preds)
        all_folds.append(np.full(len(fold_labels), fold))

    all_probs = np.concatenate(all_probs, axis=0)   # (N, C)
    all_labels = np.concatenate(all_labels, axis=0) # (N,)
    all_preds = np.concatenate(all_preds, axis=0)   # (N,)
    all_folds = np.concatenate(all_folds, axis=0)   # (N,)

    pd.DataFrame({
        "fold": all_folds,
        "label": all_labels,
        "pred": all_preds,
        **{f"prob_class_{c}": all_probs[:, c] for c in range(cfg["num_classes"])}
    }).to_csv(os.path.join(OUT_DIR, "all_multiclass_outputs.csv"), index=False)

    plt.figure(figsize=(6, 6))
    for c in range(cfg["num_classes"]):
        y_true_c = (all_labels == c).astype(int)
        y_prob_c = all_probs[:, c]

        prob_true, prob_pred = calibration_curve(
            y_true_c,
            y_prob_c,
            n_bins=10,
            strategy="uniform"
        )
        plt.plot(prob_pred, prob_true, marker="o", label=f"Class {c}")

    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfect")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Multiclass Calibration Curve (One-vs-Rest, All Folds)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "multiclass_calibration_all_folds.png"), dpi=300)
    plt.show()


if __name__ == "__main__":
    main()