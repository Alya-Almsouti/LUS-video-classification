# extract_tsne_new_training.py
import os, re, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as T
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from video_datasets.dataset import GroupedVideoDataset, collate_videos
from models.autoencoder_downstream import DAE_Downstream
from models.multitask_model import YNetVideoModel
from utils.train import configure_mask_df, build_loaders
from models.model_baseline import Baseline

# ---------- helpers ----------

def load_json(p):
    with open(p, "r") as f:
        return json.load(f)


def build_transforms(cfg):
    train_tf = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.RandomApply([T.RandomResizedCrop(cfg["img_size"], scale=(0.7, 1.0))], p=0.8),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.RandomRotation(degrees=10)], p=0.8),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    val_tf = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])
    return train_tf, val_tf


def make_datasets_and_loaders(fold, cfg, train_tf, val_tf):
    splits_df = pd.read_csv(os.path.join(cfg["splits_dir"], "splits_42.csv"))
    labels_df = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))

    train_ids = splits_df[splits_df["split"] != fold]["Patient_ID"].tolist()
    val_ids   = splits_df[splits_df["split"] == fold]["Patient_ID"].tolist()

    masks_flag = bool(cfg.get("seg_loss_weight", 0))
    masks_df = configure_mask_df(cfg) if masks_flag else None

    train_set = GroupedVideoDataset(
        cfg["frames_root"], train_ids, labels_df,
        cfg["max_len"], cfg["num_classes"],
        transform=train_tf, masks=masks_flag, masks_df=masks_df,
    )
    val_set = GroupedVideoDataset(
        cfg["frames_root"], val_ids, labels_df,
        cfg["max_len"], cfg["num_classes"],
        transform=val_tf, masks=masks_flag, masks_df=masks_df,
    )

    train_loader, val_loader = build_loaders(train_set, val_set, cfg)
    return train_loader, val_loader


def load_model(args, cfg, fold, device):
    model_cfg = {
        "encoder": {"patch_size": 16, "embed_dim": 768, "depth": 12, "num_heads": 12, "mlp_ratio": 4.0},
        "decoder": {"embed_dim": 512, "depth": 8, "num_heads": 6},
    }
    if cfg.get("pretrained_model_path"):
        config_path = f"{cfg['pretrained_model_path']}/config.json"
        if os.path.exists(config_path):
            pcfg = load_json(config_path)
            model_cfg = pcfg.get("model_cfg", model_cfg)

    pretrained_model_state_path = None
    if cfg.get("pretrained_model_path"):
        pretrained_model_state_path = f"{cfg['pretrained_model_path']}/fold_{fold}/best.pt"

    if args.model == "downstream":
        model = DAE_Downstream(
            encoder_model_cfg=model_cfg,
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            img_size=cfg["img_size"],
            freeze_backbone=cfg["freeze_backbone"],
            state_dict_path=pretrained_model_state_path,
            patch_agg=cfg.get("patch_aggregation", "cls"),
        ).to(device)
    else:
        model = Baseline(num_classes=cfg['num_classes'], backbone=cfg['backbone'], video_aggregator=cfg['video_aggregator'], hierarchical=cfg['hierarchical']).to(device)

    return model


def load_checkpoint(model, exp_dir, fold, which, device):
    ckpt_name = "best.pt" if which == "best" else "last.pt"
    ckpt_path = os.path.join(exp_dir, f"fold_{fold}", ckpt_name)
    state = torch.load(ckpt_path, map_location=device, weights_only = True)
    model.load_state_dict(state["model_state"], strict=True)
    return ckpt_path


def get_classifier(model, num_classes):
    linear_layers = [
        m for m in model.modules()
        if isinstance(m, nn.Linear) and getattr(m, "out_features", None) == num_classes
    ]
    if not linear_layers:
        raise RuntimeError("No Linear classifier with out_features=num_classes found.")
    return linear_layers[-1]




@torch.no_grad()
def extract_embeddings_video(model, loader, cfg, device):
    model.eval()
    clf = get_classifier(model, cfg["num_classes"])

    feats_all, y_all, preds_all = [], [], []
    buf = {}

    def hook(m, inp, out):
        buf["x"] = inp[0].detach()

    h = clf.register_forward_hook(hook)

    for batch in tqdm(loader, desc="embed_video"):
        images = batch[0].to(device)
        labels = batch[2].to(device).long()
        attn_masks = batch[3].to(device, non_blocking=True)
        ids = batch[4]

        logits = model(images, attn_masks)
        if isinstance(logits, tuple):
            logits = logits[1]
        preds = logits.argmax(1)

        mask = preds != labels
        if mask.any():
            wrong_labels = labels[mask]
            wrong_preds = preds[mask]

            for i, m in enumerate(mask):
                if m:
                    print(
                        f"ID: {ids[i]} | "
                        f"True: {labels[i].item()} | "
                        f"Pred: {preds[i].item()}"
                    )

        feats = buf["x"]
        feats_all.append(feats.cpu().numpy())
        y_all.append(labels.cpu().numpy())
        preds_all.append(preds.cpu().numpy())
        buf.clear()

    h.remove()

    X = np.concatenate(feats_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    p = np.concatenate(preds_all, axis=0)
    return X, y, p


@torch.no_grad()
def extract_embeddings_frames(args, model, loader, cfg, device):
    model.eval()
    if args.model == 'baseline':
        frame_proj = model.projection_layer
    else:
        frame_proj = model.frame_proj
    feats_all, y_all, preds_all = [], [], []
    buf = {}

    def hook(m, inp, out):
        buf["f"] = inp[0].detach()  # [B, T, D] before transformer aggregator

    h = frame_proj.register_forward_hook(hook)

    for batch in tqdm(loader, desc="embed_frames"):
        images = batch[0].to(device)
        labels = batch[2].to(device).long()
        attn_masks = batch[3].to(device, non_blocking=True)

        logits = model(images, attn_masks)
        if isinstance(logits, tuple):
            logits = logits[1]


        preds = logits.argmax(1)

        F = buf["f"]  # [B, T, D]
        B, T, _, _, _ = images.shape
        BT, D = F.shape

        feats_all.append(F.cpu().numpy())

        y_rep = labels.view(-1, 1).repeat(1, T).view(-1)
        p_rep = preds.view(-1, 1).repeat(1, T).view(-1)
        y_all.append(y_rep.cpu().numpy())
        preds_all.append(p_rep.cpu().numpy())
        buf.clear()

    h.remove()

    X = np.concatenate(feats_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    p = np.concatenate(preds_all, axis=0)
    return X, y, p


def tsne_and_plot(X, y, preds, out_png, title, max_points=20000, perp=40):
    if len(X) == 0:
        print("no data for", title)
        return

    if len(X) > max_points:
        idx = np.random.RandomState(42).choice(len(X), size=max_points, replace=False)
        X, y, preds = X[idx], y[idx], preds[idx]

    Z = TSNE(
        n_components=2, init="pca",
        perplexity=min(perp, max(5, len(X) // 50)),
        random_state=42
    ).fit_transform(X)

    correct = preds == y
    classes = np.unique(y)
    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"
    ]
    cmap = {c: colors[i % len(colors)] for i, c in enumerate(classes)}

    np.savez(out_png.replace(".png", "_coords.npz"), Z=Z, y=y, preds=preds)

    plt.figure(figsize=(6, 6))
    for c in classes:
        m = (y == c) & correct
        if m.any():
            plt.scatter(Z[m, 0], Z[m, 1], s=5, alpha=0.3, color=cmap[c], label=f"class {int(c)}")
        m = (y == c) & (~correct)
        if m.any():
            plt.scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.9, color=cmap[c], edgecolors="black")

    plt.title(title)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# ---------- main ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", required=True, help="path to experiment dir (has config.json and fold_* dirs)")
    p.add_argument("--fold", type=int, default=None, help="if set, only this fold")
    p.add_argument("--ckpt", choices=["best", "last"], default="best")
    p.add_argument("--perplexity", type=float, default=40)
    p.add_argument("--max_points", type=int, default=20000)
    p.add_argument("--tsne_mode", choices=["video", "frame", "both"], default="video")
    p.add_argument("--model", choices=["baseline", "downstream"], default="downstream")
    args = p.parse_args()

    cfg = load_json(os.path.join(args.exp_dir, "config.json"))
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    train_tf, val_tf = build_transforms(cfg)

    if args.fold is not None:
        folds = [args.fold]
    else:
        fold_dirs = [d for d in os.listdir(args.exp_dir) if re.match(r"^fold_\d+$", d)]
        folds = sorted(int(d.split("_")[1]) for d in fold_dirs)
    folds = [0]
    for fold in folds:
        print(f"\n=== fold {fold} ===")
        base_fold_dir = os.path.join(args.exp_dir, f"fold_{fold}")

        model = load_model(args, cfg, fold, device)
        ckpt_path = load_checkpoint(model, args.exp_dir, fold, args.ckpt, device)
        print("loaded", ckpt_path)

        train_loader, val_loader = make_datasets_and_loaders(fold, cfg, train_tf, val_tf)

        # video-level tsne
        if args.tsne_mode in ["video", "both"]:
            out_dir = os.path.join(base_fold_dir, f"tsne_video_{args.ckpt}")
            Path(out_dir).mkdir(parents=True, exist_ok=True)

            val_npz = os.path.join(out_dir, "embeddings_val_video.npz")
            if os.path.exists(val_npz):
                d = np.load(val_npz)
                X_va, y_va, p_va = d["X"], d["y"], d["preds"]
            else:
                X_va, y_va, p_va = extract_embeddings_video(model, val_loader, cfg, device)
                np.savez(val_npz, X=X_va, y=y_va, preds=p_va)
            tsne_and_plot(
                X_va, y_va, p_va,
                os.path.join(out_dir, "tsne_val_videos.png"),
                f"t-SNE val videos fold {fold}",
                max_points=args.max_points, perp=args.perplexity
            )

            train_npz = os.path.join(out_dir, "embeddings_train_video.npz")
            if os.path.exists(train_npz):
                d = np.load(train_npz)
                X_tr, y_tr, p_tr = d["X"], d["y"], d["preds"]
            else:
                X_tr, y_tr, p_tr = extract_embeddings_video(model, train_loader, cfg, device)
                np.savez(train_npz, X=X_tr, y=y_tr, preds=p_tr)
            tsne_and_plot(
                X_tr, y_tr, p_tr,
                os.path.join(out_dir, "tsne_train_videos.png"),
                f"t-SNE train videos fold {fold}",
                max_points=args.max_points, perp=args.perplexity
            )

        # frame-level tsne
        if args.tsne_mode in ["frame", "both"]:
            out_dir_f = os.path.join(base_fold_dir, f"tsne_frames_{args.ckpt}")
            Path(out_dir_f).mkdir(parents=True, exist_ok=True)

            val_npz_f = os.path.join(out_dir_f, "embeddings_val_frames.npz")
            if os.path.exists(val_npz_f):
                d = np.load(val_npz_f)
                X_va_f, y_va_f, p_va_f = d["X"], d["y"], d["preds"]
            else:
                X_va_f, y_va_f, p_va_f = extract_embeddings_frames(args,model, val_loader, cfg, device)
                np.savez(val_npz_f, X=X_va_f, y=y_va_f, preds=p_va_f)
            tsne_and_plot(
                X_va_f, y_va_f, p_va_f,
                os.path.join(out_dir_f, "tsne_val_frames.png"),
                f"t-SNE val frames fold {fold}",
                max_points=args.max_points, perp=args.perplexity
            )

            train_npz_f = os.path.join(out_dir_f, "embeddings_train_frames.npz")
            if os.path.exists(train_npz_f):
                d = np.load(train_npz_f)
                X_tr_f, y_tr_f, p_tr_f = d["X"], d["y"], d["preds"]
            else:
                X_tr_f, y_tr_f, p_tr_f = extract_embeddings_frames(args, model, train_loader, cfg, device)
                np.savez(train_npz_f, X=X_tr_f, y=y_tr_f, preds=p_tr_f)
            tsne_and_plot(
                X_tr_f, y_tr_f, p_tr_f,
                os.path.join(out_dir_f, "tsne_train_frames.png"),
                f"t-SNE train frames fold {fold}",
                max_points=args.max_points, perp=args.perplexity
            )


if __name__ == "__main__":
    main()
