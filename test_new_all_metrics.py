# eval_5fold.py
import os, re, json, argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
from tqdm import tqdm

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from video_datasets.dataset import GroupedVideoDataset
from utils.train import configure_mask_df, build_loaders
from models.autoencoder_downstream import DAE_Downstream
from models.model_baseline import Baseline

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
    f1_score,
    classification_report,
)

from test_hierarchical import hierarchical_to_4class, bc_to_4class


# ---------------- utils ----------------

def load_json(p):
    with open(p, "r") as f:
        return json.load(f)

def save_json(p, obj):
    Path(os.path.dirname(p)).mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)

def build_transforms(cfg):
    val_tf = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])
    return val_tf

def make_val_loader(fold, cfg, val_tf):
    splits_df = pd.read_csv(os.path.join(cfg["splits_dir"], "splits.csv"))
    labels_df = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))

    val_ids = splits_df[splits_df["split"] == fold]["Patient_ID"].tolist()

    masks_flag = bool(cfg.get("seg_loss_weight", 0))
    masks_df = configure_mask_df(cfg) if masks_flag else None

    val_set = GroupedVideoDataset(
        cfg["frames_root"], val_ids, labels_df,
        cfg["max_len"], cfg["num_classes"],
        transform=val_tf, masks=masks_flag, masks_df=masks_df,
    )

    # build_loaders expects (train_set, val_set). We only need val_loader.
    _, val_loader = build_loaders(val_set, val_set, cfg)
    return val_loader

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
    elif 'model_cfg' in cfg:
        model_cfg = cfg['model_cfg']

    pretrained_model_state_path = None
    if cfg.get("pretrained_model_path"):
        pretrained_model_state_path = f"{cfg['pretrained_model_path']}/fold_{fold}/best.pt"

    if args.model == "downstream":
        return DAE_Downstream(
            encoder_model_cfg=model_cfg,
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            img_size=cfg["img_size"],
            freeze_backbone=cfg["freeze_backbone"],
            state_dict_path=pretrained_model_state_path,
            patch_agg=cfg.get("patch_aggregation", "cls"),
        ).to(device)

    # baseline / hierarchical main model uses Baseline class in your codebase
    return Baseline(
        num_classes=cfg["num_classes"],
        backbone=cfg["backbone"],
        video_aggregator=cfg["video_aggregator"],
        hierarchical=cfg.get("hierarchical", None),
    ).to(device)

def load_checkpoint(model, exp_dir, fold, which, device):
    ckpt_name = "best.pt" if which == "best" else "last.pt"
    ckpt_path = os.path.join(exp_dir, f"fold_{fold}", ckpt_name)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state["model_state"], strict=True)
    model.eval()
    return ckpt_path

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

@torch.no_grad()
def run_val_baseline_or_downstream(model, loader, device, maj_vote=False):
    y_all, p_all = [], []
    for batch in tqdm(loader, desc="val", leave=False):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True).long()
        attn_masks = batch[3].to(device, non_blocking=True)
        if maj_vote:
            B, T, C, H, W = images.shape
            images = images.view(B*T, C, H, W)
            frame_logits = model(images)                        # (B*T, num_classes)
            frame_logits = frame_logits.view(B, T, -1)           # (B, T, num_classes)
            frame_preds = frame_logits.argmax(dim=-1) 
            frame_preds_masked = frame_preds.masked_fill(attn_masks == 0, -1)
            video_preds = []
            for b in range(B):
                valid = frame_preds_masked[b]
                valid = valid[valid != -1]          # keep only real frames
                video_preds.append(torch.mode(valid).values)

            video_preds = torch.stack(video_preds) 
            p_all.append(video_preds.cpu().numpy())
        else:
            logits = model(images, attn_masks)
            two_representations = False
            if isinstance(logits, tuple):
                if logits[0] is not None:
                    two_representations = True
                else:
                    logits = logits[1]
            if two_representations:
                pred_binary = logits[0].argmax(dim=1)   # 0 or 1
                pred_subtype = logits[1].argmax(dim=1) # 0,1,2
                preds = torch.where(
                    pred_binary == 0,
                    torch.zeros_like(pred_binary),  # healthy -> 0
                    pred_subtype + 1                # unhealthy -> 1,2,3
                )
            else:
                preds = logits.argmax(dim=1)
            p_all.append(preds.cpu().numpy())

        y_all.append(labels.cpu().numpy())
        

    return np.concatenate(y_all), np.concatenate(p_all)

@torch.no_grad()
def run_val_hierarchical(models, loader, device):
    """
    models = (mH, mB, mC)
      - if mH is None -> uses bc_to_4class(B,C)
      - else -> uses hierarchical_to_4class(H,B,C)
    """
    mH, mB, mC = models
    for m in (mH, mB, mC):
        if m is not None:
            m.eval()

    y_all, p_all = [], []
    for batch in tqdm(loader, desc="val", leave=False):
        labels = batch[2].to(device, non_blocking=True).long()

        pb = predict_binary(mB, batch, device)
        pc = predict_binary(mC, batch, device)

        if mH is not None:
            ph = predict_binary(mH, batch, device)
            pred4 = np.array([hierarchical_to_4class(h, b, c) for h, b, c in zip(ph, pb, pc)], dtype=np.int64)
        else:
            pred4 = np.array([bc_to_4class(b, c) for b, c in zip(pb, pc)], dtype=np.int64)

        y_all.append(labels.cpu().numpy())
        p_all.append(pred4)

    return np.concatenate(y_all), np.concatenate(p_all)

def metrics_from_y_p(y, p, labels):
    cm = confusion_matrix(y, p, labels=labels)

    precision, recall, f1, support = precision_recall_fscore_support(
        y, p, labels=labels, average=None, zero_division=0
    )
    macro_f1 = f1_score(y, p, average="macro")
    weighted_f1 = f1_score(y, p, average="weighted")

    out = {
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": {
            str(int(lbl)): {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, lbl in enumerate(labels)
        },
        "cm": cm,
        "support_total": int(cm.sum()),
    }
    return out


def summarize_across_folds(fold_reports, labels):
    summary = {
        "macro_f1": {
            "mean": float(np.mean([r["macro_f1"] for r in fold_reports])),
            "std": float(np.std([r["macro_f1"] for r in fold_reports])),
        },
        "weighted_f1": {
            "mean": float(np.mean([r["weighted_f1"] for r in fold_reports])),
            "std": float(np.std([r["weighted_f1"] for r in fold_reports])),
        },
        "per_class": {}
    }

    for lbl in labels:
        key = str(int(lbl))
        summary["per_class"][key] = {
            "precision": {
                "mean": float(np.mean([r["per_class"][key]["precision"] for r in fold_reports])),
                "std": float(np.std([r["per_class"][key]["precision"] for r in fold_reports])),
            },
            "recall": {
                "mean": float(np.mean([r["per_class"][key]["recall"] for r in fold_reports])),
                "std": float(np.std([r["per_class"][key]["recall"] for r in fold_reports])),
            },
            "f1": {
                "mean": float(np.mean([r["per_class"][key]["f1"] for r in fold_reports])),
                "std": float(np.std([r["per_class"][key]["f1"] for r in fold_reports])),
            },
            "support": {
                "mean": float(np.mean([r["per_class"][key]["support"] for r in fold_reports])),
                "std": float(np.std([r["per_class"][key]["support"] for r in fold_reports])),
            },
        }

    return summary

def mean_reports_across_folds(fold_reports, labels):
    # simple mean of per-fold per-class precision/recall/f1 + macro_f1
    out = {"macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_reports]))}
    for lbl in labels:
        key = str(int(lbl))
        out[key] = {
            "precision_mean": float(np.mean([r["per_class"][key]["precision"] for r in fold_reports])),
            "recall_mean": float(np.mean([r["per_class"][key]["recall"] for r in fold_reports])),
            "f1_mean": float(np.mean([r["per_class"][key]["f1"] for r in fold_reports])),
        }
    return out


# ---------------- main ----------------

def main():
    exp_dirs = ['baselines_hico_majority_vote',
                'baselines_usfm_majority_vote',
                'baselines_vit_small_majority_vote_2', ]

    for expdir in exp_dirs:
        # try:
            p = argparse.ArgumentParser()
            p.add_argument("--exp_dir", required=False, help="experiment dir (has config.json + fold_* dirs)")
            p.add_argument("--ckpt", choices=["best", "last"], default="best")
            p.add_argument("--model", choices=["baseline", "downstream", "hierarchical"], default="baseline")
            p.add_argument("--folds", type=int, default=5, help="number of folds to run (default=5)")
            p.add_argument("--out_dir", default=None, help="where to save results (default: <exp_dir>/eval_5fold)")

            args = p.parse_args()
            if not args.exp_dir:
                args.exp_dir = f'/l/users/alya.almsouti/checkpoints/{expdir}'
            cfg = load_json(os.path.join(args.exp_dir, "config.json"))
            device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
            

            # folds list: prefer fold_* dirs, else range(args.folds)
            fold_dirs = [d for d in os.listdir(args.exp_dir) if re.match(r"^fold_\d+$", d)]
            if fold_dirs:
                folds = sorted(int(d.split("_")[1]) for d in fold_dirs)[: args.folds]
            else:
                folds = list(range(args.folds))

            labels = list(range(cfg.get("num_classes", 4)))
            val_tf = build_transforms(cfg)

            fold_reports = []
            out_dir = args.out_dir or os.path.join(args.exp_dir, "eval_5fold")
            Path(out_dir).mkdir(parents=True, exist_ok=True)

            for fold in folds:
                print(f"\n=== fold {fold} ===")
                val_loader = make_val_loader(fold, cfg, val_tf)

                if args.model == "hierarchical":
                    mH = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_healthy_vs_not_2_vit_small_transformer', fold, device)
                    mB = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_blines_vs_not_2_vit_small_transformer', fold, device)
                    mC = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_consolidations_vs_not_2_vit_small_transformer', fold, device)

                    if mH is not None:
                        out_dir = '/home/alya.almsouti/Desktop/Thesis/VideoWise/hierarchical_results/3_models'
                    else:
                        out_dir = '/home/alya.almsouti/Desktop/Thesis/VideoWise/hierarchical_results/2_models'
                    Path(out_dir).mkdir(parents=True, exist_ok=True)

                    y, p_ = run_val_hierarchical((mH, mB, mC), val_loader, device)
                else:
                    model = load_model(args, cfg, fold, device)
                    ckpt_path = load_checkpoint(model, args.exp_dir, fold, args.ckpt, device)
                    print("loaded:", ckpt_path)
                    maj_vote = False
                    if args.model == 'baseline' and cfg['video_aggregator'] == 'majority_vote':
                        maj_vote = True
                    print('maj_vote', maj_vote)
                    y, p_ = run_val_baseline_or_downstream(model, val_loader, device,maj_vote)

                rep = metrics_from_y_p(y, p_, labels)
                fold_reports.append(rep)

                print(
                    f"macro_f1: {rep['macro_f1']:.6f} | weighted_f1: {rep['weighted_f1']:.6f}"
                )

            # only one final file
            cross_fold_summary = summarize_across_folds(fold_reports, labels)
            cross_fold_summary["folds"] = folds

            save_json(os.path.join(out_dir, "cross_fold_metrics.json"), cross_fold_summary)

            print("\n=== DONE ===")
            print("saved to:", os.path.join(out_dir, "cross_fold_metrics.json"))
            print("macro_f1:", f"{cross_fold_summary['macro_f1']['mean']:.6f} ± {cross_fold_summary['macro_f1']['std']:.6f}")
            print("weighted_f1:", f"{cross_fold_summary['weighted_f1']['mean']:.6f} ± {cross_fold_summary['weighted_f1']['std']:.6f}")
        # except Exception as e:
        #     print(e)
        #     continue
if __name__ == "__main__":
    main()



     # mH = None
            # mC = load_binary_model('/l/users/alya.almsouti/checkpoints/baselines_binary_cons_vit_small_weighted_pooling', fold, device)
            # mB = load_binary_model('/l/users/alya.almsouti/checkpoints/binary_baselines_vit_small_weighted_pooling', fold, device)