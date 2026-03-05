# extract_tsne_new_training.py
import os, re, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as T

import matplotlib
matplotlib.use("Agg")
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
from sklearn.metrics import confusion_matrix, classification_report
from test_hierarchical import hierarchical_to_4class, bc_to_4class
# ---------- helpers ----------

def load_binary_model(exp_dir, fold, device):
    with open(os.path.join(exp_dir, "config.json"), "r") as f:
        cfg = json.load(f)
    model = Baseline(num_classes=2, backbone=cfg["backbone"], video_aggregator=cfg["video_aggregator"]).to(device)

    ckpt_path = os.path.join(exp_dir, f"fold_{fold}", "best.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model

@torch.no_grad()
def predict_binary(model, batch, device):
    images = batch[0].to(device, non_blocking=True)
    attn_mask = batch[3].to(device, non_blocking=True)
    logits = model(images, attn_mask)
    return logits.argmax(dim=1).cpu().numpy()  # (B,)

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
    splits_df = pd.read_csv(os.path.join(cfg["splits_dir"], "splits.csv"))
    labels_df = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))
    print('splits fir ',os.path.join(cfg["splits_dir"], "splits.csv") )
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
    elif args.model == 'baseline' or args.model == 'hierarchical':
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
        print("No Linear classifier with out_features=num_classes found. Then it is hierarchcial :)")
        healthy_head = [
            m for m in model.modules()
            if isinstance(m, nn.Linear) and getattr(m, "out_features", None) == 2
        ]
        pathalogical_head = [
            m for m in model.modules()
            if isinstance(m, nn.Linear) and getattr(m, "out_features", None) == 3
        ]
        return healthy_head[-1], pathalogical_head[-1]
        # raise RuntimeError("No Linear classifier with out_features=num_classes found.")
    return linear_layers[-1]

@torch.no_grad()
def extract_embeddings_video_3_models(models, loader, cfg, device, print_wrong=False):
    def make_hook(buf):
        def hook(_m, inp, _out):
            buf["x"] = inp[0].detach()
        return hook

    modelh, modelb, modelc = models
    three_models = True
    if modelh is None:
        three_models = False

    for m in (modelh, modelb, modelc):
        if m is not None:
            m.eval()

    if three_models:
        clfh = get_classifier(modelh, 2)
        bufh = {}
        hh = clfh.register_forward_hook(make_hook(bufh))

    clfb = get_classifier(modelb, 2)
    clfc = get_classifier(modelc, 2)
    bufb, bufc = {}, {}
    hb = clfb.register_forward_hook(make_hook(bufb))
    hc = clfc.register_forward_hook(make_hook(bufc))

    feats_all, y_all, preds_all = [], [], []

    try:
        for batch in tqdm(loader, desc="embed_video"):
            labels = batch[2].to(device).long()
            ids = batch[4]

            pb = predict_binary(modelb, batch, device)
            pc = predict_binary(modelc, batch, device)

            if three_models:
                ph = predict_binary(modelh, batch, device)
                pred4 = torch.tensor(
                    [hierarchical_to_4class(h,b, c) for h,b, c in zip(ph,pb, pc)],
                    device=device,
                    dtype=torch.long,
                )
            else:
                pred4 = torch.tensor(
                    [bc_to_4class(b, c) for b, c in zip(pb, pc)],
                    device=device,
                    dtype=torch.long,
                )

            if print_wrong:
                mask = pred4 != labels
                if mask.any():
                    for i in torch.nonzero(mask, as_tuple=False).flatten().tolist():
                        print(f"ID: {ids[i]} | True: {labels[i].item()} | Pred: {pred4[i].item()}")

            # ensure hooks have run (predict_binary should forward through the models)
            xb, xc =  bufb.get("x"), bufc.get("x")
            if three_models:
                xh = bufh.get("x")

            mid = 0.5 * (xb + xc)
            if not three_models:
                xh = mid

            # per-sample feature picking based on TRUE label
            # 0->H, 1->B, 2->C, 3->avg(B,C)
            pick = torch.where(
                pred4[:, None] == 0, xh,
                torch.where(pred4[:, None] == 1, xb,
                            torch.where(pred4[:, None] == 2, xc, mid))
            )

            feats_all.append(pick.detach().cpu().numpy())
            y_all.append(labels.detach().cpu().numpy())
            preds_all.append(pred4.detach().cpu().numpy())

        X = np.concatenate(feats_all, axis=0)
        y = np.concatenate(y_all, axis=0)
        p = np.concatenate(preds_all, axis=0)
        labels = np.arange(4)
        cm = confusion_matrix(y, p, labels=labels)  # shape (4,4), counts

        # percentages per true-class (row-wise) and overall
        with np.errstate(divide='ignore', invalid='ignore'):
            cm_row_pct = (cm.astype(float) / cm.sum(axis=1, keepdims=True)) * 100.0
            cm_row_pct = np.nan_to_num(cm_row_pct)  # convert NaN (from zero-row) to 0

        total = cm.sum()
        cm_overall_pct = (cm.astype(float) / total) * 100.0 if total > 0 else np.zeros_like(cm, dtype=float)

        # print nicely
        print("\nConfusion matrix (counts)  rows=true, cols=pred  labels=[0,1,2,3]:")
        print(cm)
        print("\nConfusion matrix (row-wise %):")
        np.set_printoptions(precision=2, suppress=True)
        print(cm_row_pct)
        print("\nConfusion matrix (overall % of dataset):")
        print(cm_overall_pct)
        f1_macro = f1_score(y, p, average="macro")
        print(f"Macro F1: {f1_macro:.6f}")
        report = classification_report(
            y, p,
            labels=labels,
            target_names=[f"class_{i}" for i in labels],
            digits=4
        )
        print(report)
        return X, y, p

    finally:
        if three_models:
            hh.remove()
        hb.remove()
        hc.remove()


from sklearn.metrics import f1_score

@torch.no_grad()
def extract_embeddings_video(model, loader, cfg, device, print_wrong=False, return_f1=True):
    print("extracting vid embeds")
    model.eval()
    clf = get_classifier(model, cfg["num_classes"])

    # buffers for captured inputs to classifier heads
    buf = {}

    def make_hook(key):
        def hook(_m, inp, _out):
            buf[key] = inp[0].detach()
        return hook

    hooks = []
    two_representations = isinstance(clf, tuple)

    if two_representations:
        healthy_head, path_head = clf
        print("heads:", clf)
        hooks.append(healthy_head.register_forward_hook(make_hook("h")))
        hooks.append(path_head.register_forward_hook(make_hook("p")))
    else:
        hooks.append(clf.register_forward_hook(make_hook("x")))

    feats_all, y_all, preds_all = [], [], []

    for batch in tqdm(loader, desc="embed_video"):
        images = batch[0].to(device)
        labels = batch[2].to(device).long()
        attn_masks = batch[3].to(device, non_blocking=True)
        ids = batch[4]

        logits = model(images, attn_masks)
        

        if two_representations:
            xh, xp = buf.get("h"), buf.get("p")
            # label==0 -> healthy embedding, else -> pathological embedding
            feats = torch.where(labels[:, None] == 0, xh, xp)
            pred_binary = logits[0].argmax(dim=1)   # 0 or 1
            pred_subtype = logits[1].argmax(dim=1) # 0,1,2
            preds = torch.where(
                pred_binary == 0,
                torch.zeros_like(pred_binary),  # healthy -> 0
                pred_subtype + 1                # unhealthy -> 1,2,3
            )
        else:
            if isinstance(logits, tuple):
                logits = logits[1]
            feats = buf.get("x")
            preds = logits.argmax(1)

        mask = preds != labels
        if mask.any():
            for i, m in enumerate(mask):
                if m:
                    print(
                        f"ID: {ids[i]} | "
                        f"True: {labels[i].item()} | "
                        f"Pred: {preds[i].item()}"
                    )


        feats_all.append(feats.cpu().numpy())
        y_all.append(labels.cpu().numpy())
        preds_all.append(preds.cpu().numpy())
        buf.clear()

    for h in hooks:
        h.remove()

    X = np.concatenate(feats_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    p = np.concatenate(preds_all, axis=0)


    labels = np.arange(4)
    cm = confusion_matrix(y, p, labels=labels)  # shape (4,4), counts

    # percentages per true-class (row-wise) and overall
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_row_pct = (cm.astype(float) / cm.sum(axis=1, keepdims=True)) * 100.0
        cm_row_pct = np.nan_to_num(cm_row_pct)  # convert NaN (from zero-row) to 0

    total = cm.sum()
    cm_overall_pct = (cm.astype(float) / total) * 100.0 if total > 0 else np.zeros_like(cm, dtype=float)

    # print nicely
    print("\nConfusion matrix (counts)  rows=true, cols=pred  labels=[0,1,2,3]:")
    print(cm)
    print("\nConfusion matrix (row-wise %):")
    np.set_printoptions(precision=2, suppress=True)
    print(cm_row_pct)
    print("\nConfusion matrix (overall % of dataset):")
    print(cm_overall_pct)
    f1_macro = f1_score(y, p, average="macro")
    print(f"Macro F1: {f1_macro:.6f}")
    report = classification_report(
        y, p,
        labels=labels,
        target_names=[f"class_{i}" for i in labels],
        digits=4
    )
    print(report)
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

    # for preplexity in [10, 30, 70, 90]:

    # out_png = '.'.join(out_png.split('.')[-1]) + f"_prep_{preplexity}.png"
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

    # np.savez(out_png.replace(".png", "_coords.npz"), Z=Z, y=y, preds=preds)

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
    print('fig saved to ', out_png)


# ---------- main ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", required=False, help="path to experiment dir (has config.json and fold_* dirs)")
    p.add_argument("--fold", type=int, default=None, help="if set, only this fold")
    p.add_argument("--ckpt", choices=["best", "last"], default="best")
    p.add_argument("--perplexity", type=float, default=40)
    p.add_argument("--max_points", type=int, default=20000)
    p.add_argument("--tsne_mode", choices=["video", "frame", "both"], default="video")
    p.add_argument("--model", choices=["baseline", "downstream", "hierarchical"], default="downstream")
    args = p.parse_args()

    if not args.exp_dir:
        args.exp_dir = '/l/users/alya.almsouti/checkpoints/baselines_vit_small_transformer_2'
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

        if args.model != 'hierarchical':
            base_fold_dir = os.path.join(args.exp_dir, f"fold_{fold}")
            model = load_model(args, cfg, fold, device)
            ckpt_path = load_checkpoint(model, args.exp_dir, fold, args.ckpt, device)
        else:
            # mH = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_healthy_vs_not_2_vit_small_transformer', fold, device)
            # mB = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_blines_vs_not_2_vit_small_transformer', fold, device)
            # mC = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_consolidations_vs_not_2_vit_small_transformer', fold, device)


            mH = None
            mC = load_binary_model('/l/users/alya.almsouti/checkpoints/baselines_binary_cons_vit_small_weighted_pooling', fold, device)
            mB = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_baselines_vit_small_weighted_pooling', fold, device)
            if mH is not None:
                base_fold_dir = os.path.join("/home/alya.almsouti/Desktop/Thesis/VideoWise/hierarchical_results/3_models_tsne_video_best")
            else:    
                base_fold_dir = os.path.join("/home/alya.almsouti/Desktop/Thesis/VideoWise/hierarchical_results/2_models")
        

        train_loader, val_loader = make_datasets_and_loaders(fold, cfg, train_tf, val_tf)

        # video-level tsne
        if args.tsne_mode in ["video", "both"]:
            out_dir = os.path.join(base_fold_dir, f"tsne_video_{args.ckpt}")
            Path(out_dir).mkdir(parents=True, exist_ok=True)

            val_npz = os.path.join(out_dir, "embeddings_val_video.npz")
            if os.path.exists(val_npz):
                print('val_npz',val_npz)
                d = np.load(val_npz)
                X_va, y_va, p_va = d["X"], d["y"], d["preds"]
            else:
                if args.model == 'hierarchical':
                    X_va, y_va, p_va = extract_embeddings_video_3_models((mH, mB,mC), val_loader, cfg, device)
                else:
                    X_va, y_va, p_va = extract_embeddings_video(model, val_loader, cfg, device)
                np.savez(val_npz, X=X_va, y=y_va, preds=p_va)
            tsne_and_plot(
                X_va, y_va, p_va,
                os.path.join(out_dir, "tsne_val_videos.png"),
                f"t-SNE val videos fold {fold}",
                max_points=args.max_points, perp=args.perplexity
            )
            return
            train_npz = os.path.join(out_dir, "embeddings_train_video.npz")
            if os.path.exists(train_npz):
                d = np.load(train_npz)
                X_tr, y_tr, p_tr = d["X"], d["y"], d["preds"]
            else:
                if args.model == 'hierarchical':
                    X_va, y_va, p_va = extract_embeddings_video_3_models((mH,mB,mC), train_loader, cfg, device)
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
