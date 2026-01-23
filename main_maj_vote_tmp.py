import os
import time
import random
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import wandb
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pandas as pd
import torchvision.transforms.v2 as T
import re
from datetime import datetime
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
import json
# --- your modules ---
from utils.core import *
from utils.core import _metrics_from_preds
from video_datasets.dataset import GroupedVideoDataset, collate_videos
from video_datasets.mask_dataset import FrameMaskDataset
from models.model_baseline import Baseline
import torch.nn.functional as F
from types import MethodType


# =========================
# Config
# =========================
# torch.autograd.set_detect_anomaly(True)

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


CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "temp", 

    "backbone":"vit_small",
    "video_aggregator": "majority_vote",

    # "resume" : f"{save_dir}/baselines_hico_weighted_pooling",
    # "resume_run_id":"g8ct9r8t",
    # data
    "splits_dir":f'{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes',
    "mask_paths_csv":f'{dataset_root_dir}masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv',
    "frames_root":f'{dataset_root_dir}Lung_Database_Frames',

    "n_splits" : 5,
    "img_size": 224,
    "num_classes":4,
    "max_len" : 150,
    "batch_size": 1,
    "frame_batch_size":64,

    "use_masks_loss": {
        "weight": 4.0,
        "heads": (0,1,2,3,4,5),
        "block_index": 0,
        "smoothing_eps": 0.1,
        "soft_loss":True
    },

    # training
    "device": "cuda:3" if torch.cuda.is_available() else "cpu",
    "epochs": 100,
    "num_workers": 2,
    "learning_rate": 1e-5,
    "backbone_learning_rate": 5e-6,
    "weight_decay": 0.01,

    "probing_epochs":3,

    "seed": 42,
    "print_every": 50,
    "patience": 20,      
    "optimizer": "adamw",  

    "label_smoothing":0.1,

    "embedding_dim": 512,
    "save_dir": save_dir,

    "freeze_backbone":0
}


WANDB_KEYS = ["backbone","video_aggregator", "use_masks_loss"]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}


@torch.no_grad()
def maybe_save_attn_vs_heat_6heads(
    heats,        # list of 6 tensors [196,196]
    attns,        # list of 6 tensors [196,196]
    head_ids,     # list of 6 ints
    mask_attn_dir: str,
    tag: str,
):
    Path(mask_attn_dir).mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 6, figsize=(16, 8))

    for i in range(6):
        h = heats[i].numpy()
        a = attns[i].numpy()

        axes[0, i].imshow(h, aspect="auto")
        axes[0, i].set_title(f"Heat – head {head_ids[i]}")
        axes[0, i].axis("off")

        axes[1, i].imshow(a, aspect="auto")
        axes[1, i].set_title(f"Attn – head {head_ids[i]}")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(mask_attn_dir, f"{tag}.png"), dpi=150)
    plt.close(fig)


def attn_multihead_side_dilation_loss_softened(
    attn_full,          # (B,H,N,N)
    masks,              # (B,1,224,224)
    heads=(0,1,2,3),
    dilate_every=2,
    thr=0.1,
    eps=0.1,
    mask_attn_dir=None,
    debug_p=0.01,
    epoch=None,
    step=None,
    prefix="train",
):
    do_save = (mask_attn_dir is not None) and (random.random() < debug_p)
    vis_heats, vis_attns, vis_heads = [], [], []
    B, _, N, _ = attn_full.shape
    device = attn_full.device

    # ---- 14x14 binary ----
    m14 = F.avg_pool2d(masks.to(device).float(), 16, 16)          # (B,1,14,14)
    base = (m14 > thr).float()                                   # (B,1,14,14)

    # ---- side mask (from first positive row down) ----
    side = torch.zeros_like(base)
    for b in range(B):
        pos = (base[b, 0] > 0).nonzero()
        if pos.numel():
            side[b, 0, pos[:, 0].min():] = 1.0

    # ---- gaussian blur ----
    def get_gaussian_blur(mask, k=9, sigma_y=3.0, sigma_x=1.0):
        c = torch.arange(k, device=device) - k // 2
        yy, xx = torch.meshgrid(c, c, indexing="ij")

        ker = torch.exp(-(xx**2)/(2*sigma_x**2) - (yy**2)/(2*sigma_y**2))

        ker = (ker / ker.max())[None, None]   # center = 1

        soft = F.conv2d(mask.float(), ker, padding=k // 2)
        soft = soft / soft.amax(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        return soft
    
    # one-step 8-neighborhood dilation
    def dilate8(x):
        return (F.conv2d((x > 0).float(), torch.ones(1,1,3,3, device=device), padding=1) > 0).float()

    losses, cur = [], base
    for idx, head_idx in enumerate(heads):
        if idx != 0 and idx % dilate_every == 0:
            cur = dilate8(cur)                              # keep side + keep soft weights
        soft = get_gaussian_blur(cur) * side                #(B,1,14,14)
        v = soft.flatten(2).squeeze(1)                      # (B,196)
        heat = v[:, :, None] * v[:, None, :]                # (B,196,196)
        heat = heat * (1 - eps) + 0.5 * eps
        heat_probs = heat / heat.sum(dim=-1, keepdim=True).clamp_min(1e-6) 
        
        attn = attn_full[:, head_idx, 1:, 1:].clamp(1e-6, 1 - 1e-6)        # (B,196,196)
        loss = F.kl_div(attn.log(), heat_probs, reduction="batchmean")
        losses.append(loss)

        if do_save:
            # store ONLY batch element 0, and detach to avoid graph references
            vis_heats.append(heat_probs[0].detach().cpu())
            vis_attns.append(attn[0].detach().cpu())
            vis_heads.append(head_idx)
        
    if do_save:
        tag = f"{prefix}_e{epoch:03d}_s{step:05d}"
        maybe_save_attn_vs_heat_6heads(
            heats=vis_heats,
            attns=vis_attns,
            head_ids=vis_heads,
            mask_attn_dir=mask_attn_dir,
            tag=tag,
        )

    return torch.stack(losses).mean()

def attn_multihead_side_dilation_loss(
    attn_full,          # [B, H, N, N]
    masks,              # [B, 1, 224, 224] (or any multiple of 16)
    heads=(0,1,2,3),
    dilate_every = 2, 
    thr=0.1,
    eps=0.1,
    high=1.0,
    low=0.0,
    mask_attn_dir=None,
    debug_p=0.01,
    epoch=None,
    step=None,
    prefix="train",
):
    do_save = (mask_attn_dir is not None) and (random.random() < debug_p)
    vis_heats, vis_attns, vis_heads = [], [], []

    device = attn_full.device
    B, Hh, N, _ = attn_full.shape
    H14 = W14 = 14
    L = H14 * W14

    masks = masks.to(device)
    masks_14 = F.avg_pool2d(masks, kernel_size=16, stride=16)          # [B,1,14,14]
    good0 = (masks_14 > thr).float()                                   # [B,1,14,14]

    def make_side_mask(good):  # good: [B,1,14,14]
        side_mask = torch.zeros_like(good)
        for b in range(B):
            ys = torch.where(good[b, 0] > 0.5)[0]

            if len(ys) > 0:
                y_min = ys.min()
                side_mask[b, 0, y_min:, :] = 1.0  # line + everything below

        return side_mask

    def dilate_8(mask):  # one step, 8-neighborhood, [B,1,14,14] -> [B,1,14,14]
        m = (mask > 0.5).float()
        k = torch.ones((1, 1, 3, 3), device=device)
        return (F.conv2d(m, k, padding=1) > 0).float()

    losses = []
    side = make_side_mask(good0)               # side mask from ORIGINAL good0
    last_good = good0.clone()
    for idx, head_idx in enumerate(heads):
        if idx != 0 and idx% dilate_every == 0:
            good = dilate_8(last_good)
            good = good * side
            last_good = good.clone()
        # visualize(last_good[0, 0].cpu().numpy(), title=f"Good patch mask for head {head_idx} after dilation steps")
        good_flat = last_good.flatten(1)                    # [B,196]
        heat = low + (high - low) * (good_flat[:, :, None] * good_flat[:, None, :])  # [B,196,196]
        heat = heat * (1 - eps) + 0.5 * eps            # keep away from {0,1}
        # visualize(heat[0].cpu().numpy(), title=f"Target heatmap for head {head_idx}")
        attn = attn_full[:, head_idx, 1:, 1:].clamp(1e-6, 1 - 1e-6)     # [B,196,196]
        losses.append(F.binary_cross_entropy(attn, heat))

        if do_save and len(vis_heats) < 4:
            # store ONLY batch element 0, and detach to avoid graph references
            vis_heats.append(heat[0].detach().cpu())
            vis_attns.append(attn[0].detach().cpu())
            vis_heads.append(head_idx)

    if do_save and len(vis_heats) == 4:
        tag = f"{prefix}_e{epoch:03d}_s{step:05d}"
        maybe_save_attn_vs_heat_4heads(
            heats=vis_heats,
            attns=vis_attns,
            head_ids=vis_heads,
            mask_attn_dir=mask_attn_dir,
            tag=tag,
        )
    return torch.stack(losses).mean()

def enable_attn_capture(model, block_i: int):
    """
    Monkey-patch timm Attention.forward in block_i to store:
      model.blocks[block_i].attn.last_attn  # [B, H, T, T]
    This is the *pure softmax* attention (pre-dropout), with gradients.
    """
    attn = model.blocks[block_i].attn 
    # print('is attn.fused_attn:', attn.fused_attn)
    # print(inspect.getsource(attn.forward))
    def forward_with_capture(self, x):
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) # [3, B, H, N, Hd] 
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        self.last_attn = attn 
        attn = self.attn_drop(attn)
        x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    attn.forward = MethodType(forward_with_capture, attn)
    return model
# =========================
# Train / Val loops
# =========================
def train_one_epoch_frames(model, loader_frames, loader_videos, criterion, optimizer, scheduler, device, cfg, mask_attn_dir, epoch):
    model.train()
    total_loss = 0.0
    total_samples = 0
    total_cls_loss = 0
    total_mask_loss = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader_frames, desc="Train", leave=False)

    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[-1].to(device, non_blocking=True)


        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss_cls = criterion(logits, labels)

        loss_attn = torch.zeros((), device=device)

        if cfg['use_masks_loss']:
            masks = batch[1].to(device, non_blocking=True)
            attn_full = model.image_encoder.blocks[cfg['use_masks_loss']['block_index']].attn.last_attn
            if "soft_loss" in cfg['use_masks_loss'] and cfg['use_masks_loss']['soft_loss']:
                loss_attn =  attn_multihead_side_dilation_loss_softened(attn_full, masks, heads=cfg['use_masks_loss']['heads'], eps=cfg['use_masks_loss']['smoothing_eps'],mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="train")
            else:
                loss_attn = attn_multihead_side_dilation_loss(attn_full, masks, heads=cfg['use_masks_loss']['heads'], mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="train")
        
        loss = loss_cls + cfg['use_masks_loss']['weight'] * loss_attn


        # backwards
        loss.backward()
        optimizer.step()

         # bookkeeping
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_cls_loss += loss_cls.item() * bs
        total_mask_loss += loss_attn.item() * bs
        total_samples += bs

        if step % cfg["print_every"] == 0:
            pbar.set_postfix({
                "loss": f"{total_loss/total_samples:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

    if scheduler is not None:
        scheduler.step()

    pbar = tqdm(loader_videos, desc="Train", leave=False)
    model.eval()
    with torch.no_grad():
        for step, batch in enumerate(pbar, 1):
            images = batch[0].to(device, non_blocking=True)
            labels = batch[2].to(device, non_blocking=True)
            attn_mask = batch[3].to(device, non_blocking=True) # (B, T) 1=valid, 0=pad

            B, T, C, H, W = images.shape
            images = images.view(B*T, C, H, W)
            # frame-level logits
            frame_logits = model(images)                        # (B*T, num_classes)
            frame_logits = frame_logits.view(B, T, -1)          # (B, T, num_classes)

            # frame predictions
            frame_preds = frame_logits.argmax(dim=-1)           # (B, T)

            # majority vote per video (ignoring padded frames)
            # Set padded positions to an invalid class index (e.g., -1)
            frame_preds_masked = frame_preds.masked_fill(attn_mask == 0, -1)  # (B, T)

            video_preds = []
            for b in range(B):
                valid = frame_preds_masked[b]
                valid = valid[valid != -1]          # keep only real frames
                video_preds.append(torch.mode(valid).values)

            video_preds = torch.stack(video_preds) 

            all_preds.extend(video_preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN TRAIN] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN TRAIN] predictions: ',[all_preds[i] for i in indices])
    print('[IN TRAIN] labels: ',[all_labels[i] for i in indices])

    epoch_loss = total_loss / max(1, total_samples)
    cls_epoch_loss = total_cls_loss / max(1, total_samples)
    mask_epoch_loss = total_mask_loss / max(1, total_samples)
    m = _metrics_from_preds(all_labels, all_preds, cfg)

    return {
        "loss": epoch_loss,
        "cls_epoch_loss": cls_epoch_loss, 
        "mask_epoch_loss": mask_epoch_loss,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm" : m["confusion_matrix_norm"]
    }


@torch.no_grad()
def validate_one_epoch_frames(model, loader_frames,loader_videos, criterion, device, cfg, mask_attn_dir, epoch):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_cls_loss = 0
    total_mask_loss = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader_frames, desc="Val", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[-1].to(device, non_blocking=True)

        logits = model(images)
        loss_cls = criterion(logits, labels)

        loss_attn = torch.zeros((), device=device)

        if cfg['use_masks_loss']:
            masks = batch[1].to(device, non_blocking=True)
            attn_full = model.image_encoder.blocks[cfg['use_masks_loss']['block_index']].attn.last_attn
            if "soft_loss" in cfg['use_masks_loss'] and cfg['use_masks_loss']['soft_loss']:
                loss_attn =  attn_multihead_side_dilation_loss_softened(attn_full, masks, heads=cfg['use_masks_loss']['heads'], eps=cfg['use_masks_loss']['smoothing_eps'],mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="val")
            else:
                loss_attn = attn_multihead_side_dilation_loss(attn_full, masks, heads=cfg['use_masks_loss']['heads'], mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="val")
        
        loss = loss_cls + cfg['use_masks_loss']['weight'] * loss_attn

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_cls_loss += loss_cls.item() * bs
        total_mask_loss += loss_attn.item() * bs
        total_samples += bs
    epoch_loss = total_loss / max(1, total_samples)
    cls_epoch_loss = total_cls_loss / max(1, total_samples)
    mask_epoch_loss = total_mask_loss / max(1, total_samples)

    pbar = tqdm(loader_videos, desc="Val", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True) # (B, T) 1=valid, 0=pad

        B, T, C, H, W = images.shape
        images = images.view(B*T, C, H, W)
        # frame-level logits
        frame_logits = model(images)                        # (B*T, num_classes)
        frame_logits = frame_logits.view(B, T, -1)          # (B, T, num_classes)

        # frame predictions
        frame_preds = frame_logits.argmax(dim=-1)           # (B, T)

        # majority vote per video (ignoring padded frames)
        # Set padded positions to an invalid class index (e.g., -1)
        frame_preds_masked = frame_preds.masked_fill(attn_mask == 0, -1)  # (B, T)

        video_preds = []
        for b in range(B):
            valid = frame_preds_masked[b]
            valid = valid[valid != -1]          # keep only real frames
            video_preds.append(torch.mode(valid).values)

        video_preds = torch.stack(video_preds) 

        all_preds.extend(video_preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN VAL] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN VAL] predictions: ', [all_preds[i] for i in indices])
    print('[IN VAL] labels: ', [all_labels[i] for i in indices])

    m = _metrics_from_preds(all_labels, all_preds, cfg)

    return {
        "loss": epoch_loss,
        "cls_epoch_loss": cls_epoch_loss, 
        "mask_epoch_loss": mask_epoch_loss,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm" : m["confusion_matrix_norm"]
    }


# =========================
# Main
# =========================
def main():
    cfg = CFG
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"temps_{cfg['backbone']}_{cfg['video_aggregator']}_softened_mask_loss"
    resume_path = cfg.get("resume")
    if resume_path:
        run_name = cfg["resume"].split('/')[-1]

    exp_name = run_name

    # exp_name = f"{run_name}_{timestamp}"

    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    print(f"Using device: {device}")


    # datasets / loaders
    train_transforms = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
            T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.7, 1.0))], p=0.8),
            T.RandomHorizontalFlip(0.5),
            T.RandomApply([T.RandomRotation(degrees=10)], p=0.8),
            T.ToTensor(),
            T.Lambda(lambda x: add_speckle_noise(x) if random.random() < 0.8 else x),
            T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD),),
        ]
    )
    val_transforms = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
            T.ToTensor(),
            T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD),),
        ]
    )
    # get 5 cross fold information
    # get 5 cross fold information
    mask_paths_df = pd.read_csv(cfg["mask_paths_csv"])
    mask_paths_df = mask_paths_df[mask_paths_df['valid']]
    mask_paths_df['mask_path'] = mask_paths_df['mask_path'].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point",
        cfg['frames_root'],
        regex=False
    )
    mask_paths_df['mask_path'] = mask_paths_df['mask_path'].str.replace(
        r"/z(\d+)/", r"/Z\1/", regex=True
    )
    mask_paths_df["patient"] = mask_paths_df["patient_zone_id"].astype(str).str.split("_").str[0]

    patients = mask_paths_df["patient"].unique()

    labels_csv_path = os.path.join(cfg["splits_dir"], 'data_patient_zone_with_labels.csv')
    csv_file_path = os.path.join(cfg["splits_dir"], 'splits.csv')
    csv_file = pd.read_csv(csv_file_path)
    labels_df = pd.read_csv(labels_csv_path)

    start_fold = 0
    if resume_path and os.path.isdir(resume_path):
        fold_dirs = [d for d in os.listdir(resume_path) if re.match(r'^fold_\d+$', d)]
        fold_nums = [int(d.split('_')[1]) for d in fold_dirs]
        start_fold = max(fold_nums) if fold_nums else 0
        ckpt_path = os.path.join(resume_path, f'fold_{start_fold}', 'last.pt')
        ckpt = torch.load(ckpt_path, map_location=device,weights_only=True)
        cfg_old = ckpt.get("cfg", cfg)
        cfg = {**cfg_old, "resume_run_id": cfg["resume_run_id"]}
        print(f"Resuming from: {resume_path} fold: {start_fold} with runname: {run_name} and resume_run id: {cfg['resume_run_id']}" )

    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")
    
    best_val_metrics, corresponding_train_metrics = {}, {}

    for fold in range(start_fold, cfg["n_splits"]):
        mask_attn_dir = os.path.join(cfg["save_dir"], exp_name, f"fold_{fold}", "mask_vis")
        # Video Dataset for validation
        train_set_ids = csv_file[csv_file['split'] != fold]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == fold]['Patient_ID'].tolist()
    
        train_set = GroupedVideoDataset(cfg["frames_root"],train_set_ids,labels_df,cfg["max_len"],cfg['num_classes'], transform=train_transforms)
        val_set = GroupedVideoDataset(cfg["frames_root"],val_set_ids,labels_df,cfg["max_len"],cfg['num_classes'],transform=val_transforms)

        train_loader = DataLoader(
            train_set,
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=cfg["num_workers"],
            collate_fn=collate_videos,
            pin_memory=True,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_set,
            batch_size=cfg["batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            collate_fn=collate_videos,
            pin_memory=True,
            drop_last=False,
        )


        train_set_frames = FrameMaskDataset(train_set_ids,mask_paths_df, transform=train_transforms, labels_df=labels_df)
        val_set_frames = FrameMaskDataset(val_set_ids,mask_paths_df, transform=val_transforms,labels_df=labels_df)
        train_loader_frames = DataLoader(
                train_set_frames,
                batch_size=cfg["frame_batch_size"],
                shuffle=True,
                num_workers=cfg["num_workers"],
                pin_memory=True,
                drop_last=False,
        )
        val_loader_frames = DataLoader(
            val_set_frames,
            batch_size=cfg["frame_batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            drop_last=False,
        )

        print('Train and Val set sizes', len(train_set_frames), len(val_set_frames))

        # model
        model = Baseline(backbone=cfg['backbone'], video_aggregator=cfg['video_aggregator'])
        if cfg['use_masks_loss'] is not None:
            enable_attn_capture(model.image_encoder, cfg['use_masks_loss']['block_index'])
        if cfg['freeze_backbone'] == 0:
            print('Full UNFREEZE')
            model.enable_partial_fituning()
        model.to(device)
        print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")

        # loss / optimizer
        labels = train_set_frames.labels
        
        present_classes = np.unique(labels)

        cw_present = compute_class_weight(
            class_weight="balanced",
            classes=present_classes,
            y=np.array(labels),
        )

        # expand to full length = num_classes; set 0 for absent classes
        full_weights = np.zeros(cfg["num_classes"], dtype=np.float32)
        full_weights[present_classes] = cw_present.astype(np.float32)

        class_weights = full_weights.tolist()
        class_weights_tensor = torch.tensor(full_weights, dtype=torch.float32, device=device)
        print(f"Computed class weights: {class_weights}")
        
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing = cfg['label_smoothing'])

        val_criterion = nn.CrossEntropyLoss()

        #  optimzer and scheduler
        bb_params = list(model.image_encoder.parameters())
        rest_params = [p for n, p in model.named_parameters()
                       if not n.startswith("image_encoder")]
        
        backbone_lr_init = 0.0
        optimizer = optim.AdamW(
            [
                {"params": bb_params,   "lr": backbone_lr_init, "weight_decay": cfg["weight_decay"]},
                {"params": rest_params, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]},
            ]
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg["epochs"],
            eta_min=cfg["learning_rate"] * 0.1,)

        # --- wandb init ---
        if cfg["use_wandb"]:
            if resume_path:
                wandb.init(project=cfg["project"],entity="alya-almsouti-mbzuai",id=cfg["resume_run_id"],resume="must")
            else:
                wandb_cfg["fold"] = fold
                wandb.init(project=cfg["project"], entity = "alya-almsouti-mbzuai", name=run_name, config=wandb_cfg)
            wandb.define_metric("epoch")
            wandb.define_metric("train/*", step_metric="epoch")
            wandb.define_metric("val/*", step_metric="epoch")
        
        # training
        start_epoch = 0
        best_f1 = float("-inf")
        history = {"train_loss": [], "train_f1": [], "val_loss": [], "val_f1": []}
        epochs_no_improve = 0

        if resume_path:
            model.load_state_dict(ckpt["model_state"], strict=False)
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            start_epoch = ckpt.get("epoch", 0)
            history = ckpt.get("history", history)
            best_f1 = max(best_f1, max(history.get("val_f1", [-float("inf")])))
            
            if start_epoch >  cfg['probing_epochs'] and cfg['freeze_backbone'] > 2:
                model.enable_partial_fituning()
            resume_path = None

        for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
            print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[0]['lr']:.2e})")

            start = time.time()

            train_metrics = train_one_epoch_frames(model, train_loader_frames, train_loader, criterion, optimizer, scheduler, device, cfg , mask_attn_dir, epoch)
            val_metrics = validate_one_epoch_frames(model, val_loader_frames, val_loader, val_criterion, device, cfg, mask_attn_dir, epoch)


            history["train_loss"].append(train_metrics['loss'])
            history["train_f1"].append(train_metrics['f1_macro'])
            history["val_loss"].append(val_metrics['loss'])
            history["val_f1"].append(val_metrics['f1_macro'])

            elapsed = time.time() - start
            print(f"Epoch {epoch} | {elapsed/60:.1f}m | "
                f"train: loss {train_metrics['loss']:.4f}, f1 {train_metrics['f1_macro']} | "
                f"val: loss {val_metrics['loss']:.4f}, f1 {val_metrics['f1_macro']:.4f}")

            # wandb log
            if cfg["use_wandb"]:
                wandb.log({
                    "epoch": epoch,
                    **{f"train/{k}": v for k, v in train_metrics.items() if k not in ["confusion_matrix", "confusion_matrix_norm"]},
                    **{f"val/{k}": v for k, v in val_metrics.items()if k not in ["confusion_matrix", "confusion_matrix_norm"]},
                    "lr": optimizer.param_groups[1]["lr"],
                    "backbone_lr":optimizer.param_groups[0]["lr"]
                })

            # save checkpoints
            state = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "cfg": cfg,
                "history": history,
                "epochs_no_improve":epochs_no_improve
            }

            val_f1 = val_metrics['f1_macro']
            is_best = val_f1 > best_f1
            best_path = None
            if is_best:
                best_f1 = val_f1
                epochs_no_improve = 0
                best_val_metrics[f"fold_{fold}"] = val_metrics
                corresponding_train_metrics[f"fold_{fold}"] = train_metrics
                print("✓ New best model!")
            else:
                epochs_no_improve += 1

            # print("REMOVED SAVING 1, 5, 10, 30 epochs")
            epoch_pass = None

            # if HPC == 'True' and epoch in [1, 5, 10, 30]:
            #     epoch_pass = epoch
            
            last_path, best_path = save_checkpoint(state, is_best, cfg["save_dir"],fold, exp_name,val_metrics,train_metrics,cfg["num_classes"], epoch_pass)


            if epoch == cfg['probing_epochs']:
                model.enable_partial_fituning()
                optimizer.param_groups[0]["lr"] = cfg["backbone_learning_rate"]
                # redefine scheduler 
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=cfg["epochs"] - epoch,
                    eta_min=cfg["learning_rate"] * 0.1,
                )
            
            # early stopping
            if epochs_no_improve >= cfg["patience"]:
                print(f"Early stopping triggered after {cfg['patience']} epochs without improvement.")
                break

        print(f"FOLD {fold} Training finished.")
        save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, cfg['save_dir'], exp_name, fold)

        if cfg["use_wandb"]:
            wandb.finish()


if __name__ == "__main__":
    main()
