import os
import sys
import json
import numpy as np

# Allow running from repo root or from testing/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

from video_datasets.dataset import GroupedVideoDataset, collate_videos
from models.model_baseline import Baseline  # adjust if needed

from dotenv import load_dotenv
load_dotenv()
MACHINE = os.getenv("MACHINE")
# state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
base_checkpoints_path = '/data/alyaalmsouti/'
save_dir="/data/alyaalmsouti/checkpoints"
dataset_root_dir="/data/alyaalmsouti/lungus_dataset/"

if MACHINE == "HPC":
    # state_dict_path_dir = "/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth"
    save_dir="/l/users/alya.almsouti/checkpoints"
    dataset_root_dir="/l/users/alya.almsouti/lungus_dataset/"
    base_checkpoints_path = '/l/users/alya.almsouti/'

elif MACHINE == "machine108":
    # state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
    save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
    dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"
    base_checkpoints_path =''

# ---------- mapping helpers ----------
# 3-model hierarchy: (H,B,C) -> 4-class
def hierarchical_to_4class(h, b, c):
    if h == 1:
        return 0
    if b == 1 and c == 1:
        return 3
    if b == 1:
        return 1
    if c == 1:
        return 2
    return 0

# 2-model combo: (B,C) where each model is "healthy=0 vs finding=1"
# (b,c): 00->0, 01->1, 10->2, 11->3


def bc_to_4class(b, c):
    if b == 0 and c == 0:
        return 0
    elif b == 0 and c == 1:
        return 2
    elif b == 1 and c ==0 :
        return 1
    else:
        return 3

    # return (b << 1) | c  # 2*b + c

# ---------- load a binary model for a fold ----------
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
def evaluate_fold(cfg, fold, exp_h=None, exp_b=None, exp_c=None, set_used="val"):
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    csv_splits = pd.read_csv(os.path.join(cfg["splits_dir"], "splits.csv"))
    labels_df  = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))
    ids = csv_splits[csv_splits["split"] == fold]["Patient_ID"].tolist()

    from torchvision import transforms as T
    from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
    from timm.data.transforms import str_to_pil_interp

    tf = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    ds = GroupedVideoDataset(cfg["frames_root"], ids, labels_df, 150, num_classes=4, transform=tf)
    dl = DataLoader(
        ds,
        batch_size=cfg.get("batch_size", 2),
        shuffle=False,
        num_workers=cfg.get("num_workers", 2),
        collate_fn=collate_videos,
        pin_memory=True,
        drop_last=False,
    )

    use_three = (exp_h is not None) and (exp_b is not None) and (exp_c is not None)
    use_two   = (exp_h is None) and (exp_b is not None) and (exp_c is not None)
    if not (use_three or use_two):
        raise ValueError("Provide either (exp_h, exp_b, exp_c) for 3-model or (exp_b, exp_c) for 2-model.")

    if use_three:
        mH = load_binary_model(exp_h, fold, device)
    mB = load_binary_model(exp_b, fold, device)
    mC = load_binary_model(exp_c, fold, device)

    y_true, y_pred = [], []
    for batch in tqdm(dl, desc=f"Fold {fold} ({set_used})"):
        labels = batch[2].cpu().numpy()

        pb = predict_binary(mB, batch, device)
        pc = predict_binary(mC, batch, device)

        if use_three:
            ph = predict_binary(mH, batch, device)
            pred4 = [hierarchical_to_4class(h, b, c) for h, b, c in zip(ph, pb, pc)]
        else:
            pred4 = [bc_to_4class(b, c) for b, c in zip(pb, pc)]
        print('true',labels.tolist())
        print('b, c, pred',pb,pc, pred4)

        y_true.extend(labels.tolist())
        y_pred.extend(pred4)

    f1m = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return f1m, len(y_true)

def crossfold_f1_macro(cfg, exp_h=None, exp_b=None, exp_c=None, set_used="val", out_dir=''):
    n_splits = int(cfg.get("n_splits", 5))
    fold_scores = []

    use_three = (exp_h is not None) and (exp_b is not None) and (exp_c is not None)
    use_two   = (exp_h is None) and (exp_b is not None) and (exp_c is not None)
    if not (use_three or use_two):
        raise ValueError("Provide either (exp_h, exp_b, exp_c) for 3-model or (exp_b, exp_c) for 2-model.")

    for fold in range(n_splits):
        need = [
            os.path.join(exp_b, f"fold_{fold}", "best.pt"),
            os.path.join(exp_c, f"fold_{fold}", "best.pt"),
        ] + ([os.path.join(exp_h, f"fold_{fold}", "best.pt")] if use_three else [])

        if not all(os.path.isfile(p) for p in need):
            print(f"[Skip] fold_{fold}: missing a checkpoint")
            continue

        f1m, n = evaluate_fold(cfg, fold, exp_h=exp_h, exp_b=exp_b, exp_c=exp_c, set_used=set_used)
        fold_scores.append(f1m)
        print(f"Fold {fold}: F1-macro={f1m:.4f} (n={n})")

    scores = np.array(fold_scores, dtype=float)
    with open(os.path.join(out_dir, f"crossfold_f1_macro_{set_used}.json"), "w") as f:
        json.dump({
            "scores": scores.tolist(),
            "mean": scores.mean().item(),
            "std": scores.std(ddof=0).item(),
            "n_folds": len(scores),
        }, f, indent=4)
    print(f"\n=== Cross-fold F1-macro ({set_used}) ===")
    print(f"mean={scores.mean():.4f}  std={scores.std(ddof=0):.4f}  n_folds={len(scores)}")

    return scores

# ----------- example main -----------
if __name__ == "__main__":
    # --- 3-model mode ---
    # exp_h = "/home/alyaalmsouti/VideoWise/checkpoints/binary_healthy_vs_not_2_vit_small_transformer"
    # exp_b = "/home/alyaalmsouti/VideoWise/checkpoints/binary_blines_vs_not_2_vit_small_transformer"
    # exp_c = "/home/alyaalmsouti/VideoWise/checkpoints/binary_consolidations_vs_not_2_vit_small_transformer"

    # # --- 2-model mode (healthy vs blines) + (healthy vs consolidations) ---
    exp_h = None
    exp_b = "/l/users/alya.almsouti/checkpoints/binary_baselines_vit_small_weighted_pooling"
    exp_c = "/l/users/alya.almsouti/checkpoints/baselines_binary_cons_vit_small_weighted_pooling"

    with open(os.path.join(exp_b, "config.json"), "r") as f:
        cfg = json.load(f)

    cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    
    cfg["splits_dir"] = f"{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes"
    cfg["frames_root"] = f"{dataset_root_dir}/Lung_Database_Frames"

    if exp_h is not None:
        out_dir = f"hierarchical_results/3_models"
    else:
        out_dir = f"hierarchical_results/2_models"
    os.makedirs(out_dir, exist_ok=True)
    crossfold_f1_macro(cfg, exp_h=exp_h, exp_b=exp_b, exp_c=exp_c, out_dir=out_dir)
