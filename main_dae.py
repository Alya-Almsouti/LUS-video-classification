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
from video_datasets.mask_dataset import FrameMaskDataset
from models.vit_autoencoder import VisionTransformerAutoencoder , enable_attn_capture
import torch.nn.functional as F

import torchvision
from torchvision.utils import make_grid, save_image

import subprocess
import multiprocessing as mp
from queue import Empty
# =========================
# Config
# =========================

from dotenv import load_dotenv
load_dotenv()
MACHINE = os.getenv("MACHINE")
# state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
save_dir="/data/alyaalmsouti/checkpoints"
dataset_root_dir="/data/alyaalmsouti/lungus_dataset/"

if MACHINE == "HPC":
    # state_dict_path_dir = "/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth"
    save_dir="/l/users/alya.almsouti/checkpoints"
    dataset_root_dir="/l/users/alya.almsouti/lungus_dataset/"

elif MACHINE == "machine108":
    # state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
    save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
    dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"

def ensure_rgb(img):
    return img.convert("RGB") if img.mode != "RGB" else img


# def add_gaussian_noise(x, sigma=0.1):
#     return x + torch.randn_like(x) * sigma



CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "dae-pretraining", 
    "use_imagenet_pretrained_weights" : True,
    # "resume" : "/home/alyaalmsouti/VideoWise/checkpoints/ynet_20251224_133255",
    # "resume_run_id":"9d9kav14",
    # data
    "videos_used":"all_masks", # everything, all_masks :only frames with masks, all_annotated_masks: only frames with annotated masks
    "mask_paths_csv":f'/home/alya.almsouti/.cache/kagglehub/mask_folder_paths_2.csv',
    # "mask_paths_csv":f'{dataset_root_dir}masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv',
    'splits_dir': f'/home/alya.almsouti/.cache/kagglehub/splits.csv',
    # 'splits_dir': f'{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes/splits.csv',
    # "frames_root":f'',
    "frames_root":f'{dataset_root_dir}Lung_Database_Frames',
    "img_size": 224,
    "num_workers":2,
    "batch_size": 128,
    "random_noise" : True,

    "model_cfg":{"encoder":{"patch_size": 16,"embed_dim":384, "depth":12, "num_heads":6, "mlp_ratio": 4.0}, "decoder":{"embed_dim":384, "depth":8, "num_heads":6}},
    # "model_cfg":{
    # "encoder": {
    #         "patch_size": 16,
    #         "embed_dim": 768,
    #         "depth": 12,
    #         "num_heads": 12,
    #         "mlp_ratio": 4.0
    #     },
    # "decoder": {
    #         "embed_dim": 512,
    #         "depth": 8,
    #         "num_heads": 16
    # }},
    # "batch_size": 2,

    # training
    # 'use_masks_loss': None,
    "use_masks_loss": {
        "weight": 1.0,
        "heads": [
            0,
            1,
            2,
            3,
            4,
            5
        ],
        "block_index": 11,
        "smoothing_eps": 0.1,
        "soft_loss": True
    },
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "epochs": 100,
    # "epochs": 1,
    "learning_rate": 1e-5,
    "weight_decay": 0.05,
    "optimizer": "adamw",   # or "sgd" 

    "seed": 42,
    "patience": 25,      
    "save_dir": save_dir,
}

# print("CHANGE EPOCHS")
WANDB_KEYS = [
    "batch_size","device","epochs", "learning_rate","optimizer","weight_decay","videos_used","random_noise","use_masks_loss",
]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}

# =========================
# Utils
# =========================
def _denorm_img(x: torch.Tensor, mean, std):
    """
    x: [B,3,H,W] normalized
    returns: [B,3,H,W] in [0,1]
    """
    mean = torch.as_tensor(mean, device=x.device).view(1, 3, 1, 1)
    std  = torch.as_tensor(std,  device=x.device).view(1, 3, 1, 1)
    x = x * std + mean
    return x.clamp(0, 1)


def add_gaussian_noise_in_pixel_space(x_norm, sigma=0.1, random_noise = False):
    """
    x_norm: [B,3,H,W] normalized with IMAGENET_DEFAULT_MEAN/STD
    returns: normalized noisy tensor
    """
    if random_noise:
        sigma = torch.rand(1).item() * sigma
    # 1) denorm -> pixel space [0,1]
    x_pix = _denorm_img(x_norm, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)

    # 2) add noise in pixel space, clamp
    x_pix_noisy = (x_pix + torch.randn_like(x_pix) * sigma).clamp(0, 1)

    # 3) renorm back
    mean = torch.as_tensor(IMAGENET_DEFAULT_MEAN, device=x_norm.device).view(1,3,1,1)
    std  = torch.as_tensor(IMAGENET_DEFAULT_STD,  device=x_norm.device).view(1,3,1,1)
    return (x_pix_noisy - mean) / std

@torch.no_grad()
def maybe_save_attn_vs_heat_6heads(
    heats,        # list of 6 tensors [196,196]
    attns,        # list of 6 tensors [196,196]
    head_ids,     # list of 6 ints
    mask_attn_dir: str,
    tag: str,
):
    Path(mask_attn_dir).mkdir(parents=True, exist_ok=True)
    heads_len = len(CFG['use_masks_loss']['heads'])
    fig, axes = plt.subplots(2, heads_len, figsize=(16, 8))

    for i in range(heads_len):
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

def attn_multihead_side_dilation_loss_softened_with_cls(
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
            cur = dilate8(cur)

        soft = get_gaussian_blur(cur) * side                # (B,1,14,14)
        v = soft.flatten(2).squeeze(1)                      # (B,196)

        # ---- patch->patch target ----
        heat = v[:, :, None] * v[:, None, :]                # (B,196,196)
        heat = heat * (1 - eps) + 0.5 * eps
        heat_probs = heat / heat.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        attn_pp = attn_full[:, head_idx, 1:, 1:].clamp(1e-6, 1 - 1e-6)
        loss_pp = F.kl_div(attn_pp.log(), heat_probs, reduction="batchmean")
        losses.append(loss_pp)

        # ---- CLS -> patches (ALWAYS ON) ----
        num_patches = v.size(-1)
        target_cls = v * (1.0 - eps) + eps / float(num_patches)
        target_cls = target_cls / target_cls.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        cls_attn = attn_full[:, head_idx, 0, 1:].clamp(1e-6, 1 - 1e-6)
        loss_cls = F.kl_div(cls_attn.log(), target_cls, reduction="batchmean")

        losses.append(loss_cls)        

        if do_save:
            # store ONLY batch element 0, and detach to avoid graph references
            vis_heats.append(heat_probs[0].detach().cpu())
            vis_attns.append(attn_pp[0].detach().cpu())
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
    eps=0.3,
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
        maybe_save_attn_vs_heat_6heads(
            heats=vis_heats,
            attns=vis_attns,
            head_ids=vis_heads,
            mask_attn_dir=mask_attn_dir,
            tag=tag,
        )
    return torch.stack(losses).mean()

@torch.no_grad()
def maybe_save_recon_images(
    images,
    model,
    pred,
    save_dir,
    epoch,
    step,
    p = 0.02,  # 2% chance per step
    max_items= 8,
    train=False
):
    if random.random() > p:
        return

    Path(save_dir).mkdir(parents=True, exist_ok=True)
    recon = model.unpatchify(pred)
    # denorm for viewing
    imgs = _denorm_img(images[:max_items].detach(), IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD).cpu()
    recs = _denorm_img(recon[:max_items].detach(),  IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD).cpu()

    # grid: top row inputs, bottom row recons
    grid_in  = make_grid(imgs, nrow=min(max_items, imgs.size(0)))
    grid_out = make_grid(recs, nrow=min(max_items, recs.size(0)))
    grid = torch.cat([grid_in, grid_out], dim=1)  # stack vertically

    out_path = os.path.join(save_dir, f"recon_e{epoch:03d}_s{step:05d}_t{train}.png")
    save_image(grid, out_path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu"):
    ckpt = torch.load(path, map_location=device)

    model.load_state_dict(ckpt["model_state"])

    if optimizer is not None and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])

    if scheduler is not None and "scheduler_state" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state"])

    start_epoch = ckpt.get("epoch", 0)
    best_val = min(ckpt.get("history", {}).get("val_loss", [float("inf")]))
    epochs_no_improve = ckpt.get("epochs_no_improve", 0)
    history = ckpt.get("history", {"train_loss": [], "val_loss": []})

    return start_epoch, best_val, epochs_no_improve, history
# =========================
# Train / Val loops
# =========================
def train_one_epoch(model, loader, optimizer, scheduler, device, cfg, epoch: int, recon_vis_dir: str = None, mask_attn_dir: str = None):
    model.train()
    total_loss = 0.0
    total_reconstruction_loss = 0.0
    total_mask_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)  # [B,3,H,W]
        images_noisy = add_gaussian_noise_in_pixel_space(images, sigma=0.1, random_noise=cfg['random_noise'])

        optimizer.zero_grad(set_to_none=True)

        reconstruction_loss, pred = model(images, images_noisy)   # your model already returns (loss, pred)

        if cfg['use_masks_loss'] != None:
            masks = batch[1].to(device, non_blocking=True)
            attn_full = model.blocks[cfg['use_masks_loss']['block_index']].attn.last_attn
            if "soft_loss" in cfg['use_masks_loss'] and cfg['use_masks_loss']['soft_loss']:
                loss_attn =  attn_multihead_side_dilation_loss_softened_with_cls(attn_full, masks, heads=cfg['use_masks_loss']['heads'], eps=cfg['use_masks_loss']['smoothing_eps'],mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="train")
            else:
                loss_attn = attn_multihead_side_dilation_loss(attn_full, masks, heads=cfg['use_masks_loss']['heads'], mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="train")
            loss = reconstruction_loss + cfg['use_masks_loss']['weight'] * loss_attn
        else:
            loss = reconstruction_loss

        loss.backward()
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_reconstruction_loss += reconstruction_loss.item() * bs

        if cfg['use_masks_loss'] != None:
            total_mask_loss += loss_attn.item() * bs 

        total_samples += bs

        if recon_vis_dir is not None:
            maybe_save_recon_images(images_noisy, model, pred, recon_vis_dir, epoch=epoch, step=step, p=0.01, train=True)

        if step % 10 == 0:
            pbar.set_postfix(
                loss=f"{total_loss/total_samples:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )

    if scheduler is not None:
        scheduler.step()

    return {"loss": total_loss / total_samples,
             "reconstruction_loss":total_reconstruction_loss/total_samples,
             "mask_loss": total_mask_loss/total_samples}


@torch.no_grad()
def validate_one_epoch(model, loader, device, cfg, epoch: int, recon_vis_dir: str = None, mask_attn_dir: str = None):
    model.eval()
    total_loss = 0.0
    total_reconstruction_loss = 0.0
    total_mask_loss = 0.0

    total_samples = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        images_noisy = add_gaussian_noise_in_pixel_space(images, sigma=0.1, random_noise=cfg['random_noise'])

        reconstruction_loss, pred = model(images, images_noisy)  

        if cfg['use_masks_loss'] != None:
            masks = batch[1].to(device, non_blocking=True)
            attn_full = model.blocks[cfg['use_masks_loss']['block_index']].attn.last_attn
            if "soft_loss" in cfg['use_masks_loss'] and cfg['use_masks_loss']['soft_loss']:
                loss_attn =  attn_multihead_side_dilation_loss_softened_with_cls(attn_full, masks, heads=cfg['use_masks_loss']['heads'], mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="val")
            else:
                loss_attn = attn_multihead_side_dilation_loss(attn_full, masks, heads=cfg['use_masks_loss']['heads'], mask_attn_dir=mask_attn_dir, epoch=epoch, step=step, prefix="val")
            loss = reconstruction_loss + cfg['use_masks_loss']['weight'] * loss_attn
        else:
            loss = reconstruction_loss

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs
        total_reconstruction_loss += reconstruction_loss.item() * bs

        if cfg['use_masks_loss'] != None:
            total_mask_loss += loss_attn.item() * bs 

        # optional: save a couple recon visuals during val too
        if recon_vis_dir is not None:
            maybe_save_recon_images(images_noisy, model, pred, recon_vis_dir, epoch=epoch, step=step, p=0.01, train=False)

    return {"loss": total_loss / total_samples,
             "reconstruction_loss":total_reconstruction_loss/total_samples,
             "mask_loss": total_mask_loss/total_samples}



# =========================
# Train one epoch
# =========================
# best_val_metrics, corresponding_train_metrics = {}, {}

def train_one_fold(train_set_ids, val_set_ids, mask_paths_df, train_transforms, val_transforms, run_name, exp_name, cfg, device, fold, resume_path=None):
    

    train_set = FrameMaskDataset(train_set_ids,mask_paths_df, transform=train_transforms)
    val_set = FrameMaskDataset(val_set_ids,mask_paths_df, transform=val_transforms)
    print("In FOLD ", fold)
    print('Train and Val set sizes', len(train_set), len(val_set))
    print("Combined_size = ", len(train_set) + len(val_set))

    train_loader = DataLoader(
            train_set,
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=False,
    )
    

    model = VisionTransformerAutoencoder(
        img_size=cfg["img_size"],
        # --- encoder (ViT-S/16) ---
        patch_size=cfg["model_cfg"]["encoder"]["patch_size"],
        embed_dim=cfg["model_cfg"]["encoder"]["embed_dim"],
        depth=cfg["model_cfg"]["encoder"]["depth"],
        num_heads=cfg["model_cfg"]["encoder"]["num_heads"],
        mlp_ratio=cfg["model_cfg"]["encoder"]["mlp_ratio"],
        # --- decoder ---
        decoder_embed_dim=cfg["model_cfg"]["decoder"]["embed_dim"],
        decoder_depth=cfg["model_cfg"]["decoder"]["depth"],
        decoder_num_heads=cfg["model_cfg"]["decoder"]["num_heads"],

        pretrained=cfg['use_imagenet_pretrained_weights']
    )
    if cfg['use_masks_loss'] is not None:
        enable_attn_capture(model, cfg['use_masks_loss']['block_index'])

    print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")
    model.to(device)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"],
        eta_min=cfg["learning_rate"] * 0.01,)
    # --- wandb init ---
    if cfg["use_wandb"]:
        wandb.init(project=cfg["project"], entity = "alya-almsouti-mbzuai", name=run_name, config=wandb_cfg)
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
    
    # training
    start_epoch = 0
    best_val = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "val_loss": []}

    if resume_path is not None and os.path.isfile(resume_path):
        print(f"Resuming from: {resume_path}")
        start_epoch, best_val, epochs_no_improve, history = load_checkpoint(
            resume_path, model, optimizer, scheduler, device=device
        )
        print(f"-> start_epoch={start_epoch}, best_val={best_val:.4f}, epochs_no_improve={epochs_no_improve}")



    recon_vis_dir = os.path.join(cfg["save_dir"], exp_name, f"fold_{fold}", "recon_vis")
    mask_attn_dir = os.path.join(cfg["save_dir"], exp_name, f"fold_{fold}", "mask_vis")
    best_val_metrics = {}
    corresponding_train_metrics = {}


    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[0]['lr']:.2e})")
        start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, cfg,
            epoch=epoch, recon_vis_dir=recon_vis_dir, mask_attn_dir=mask_attn_dir
        )
        val_metrics = validate_one_epoch(
            model, val_loader, device, cfg,
            epoch=epoch, recon_vis_dir=recon_vis_dir, mask_attn_dir=mask_attn_dir
        )
        
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])

        elapsed = time.time() - start
        print(
            f"Epoch {epoch} | {elapsed/60:.1f}m | "
            f"train: loss {train_metrics['loss']:.4f} | "
            f"val: loss {val_metrics['loss']:.4f}"
        )

        if cfg["use_wandb"]:
            wandb.log({
                "epoch": epoch,
                **{f"val/{k}": v for k, v in val_metrics.items()},
                **{f"train/{k}": v for k, v in train_metrics.items()},
                "lr": optimizer.param_groups[0]["lr"],
            })

        

        val_loss = val_metrics["loss"]
        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss
            epochs_no_improve = 0
            best_val_metrics= val_metrics
            corresponding_train_metrics= train_metrics
            print("✓ New best model!")
        else:
            epochs_no_improve += 1

        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "cfg": cfg,
            "history": history,
            "epochs_no_improve": epochs_no_improve,
        }

        fold_dir = os.path.join(cfg["save_dir"], exp_name, f"fold_{fold}")
        Path(fold_dir).mkdir(parents=True, exist_ok=True)

        with open(os.path.join(fold_dir, "val.json"), "w") as f:
            json.dump(best_val_metrics, f, indent=4)
        with open(os.path.join(fold_dir, "train.json"), "w") as f:
            json.dump(corresponding_train_metrics, f, indent=4)

        if is_best:
            torch.save(state, os.path.join(fold_dir, "best.pt"))

        torch.save(state, os.path.join(fold_dir, "last.pt"))

        if epochs_no_improve >= cfg["patience"]:
            print(f"Early stopping triggered after {cfg['patience']} epochs without improvement.")
            break

        # save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, cfg["save_dir"], exp_name, fold)

    if cfg["use_wandb"]:
        wandb.finish()

# Code for running parallel 

def build_transforms(cfg):
    train_transforms = T.Compose([
        T.Lambda(ensure_rgb),
        T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
        T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.7, 1.0))], p=0.8),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.RandomRotation(degrees=10)], p=0.8),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    val_transforms = T.Compose([
        T.Lambda(ensure_rgb),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])
    return train_transforms, val_transforms


def _run_fold(fold: int, gpu_id: int, cfg: Dict[str, Any], run_name: str, exp_name: str):
    # IMPORTANT: set device here per-process
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

    # build transforms inside process (prevents pickling problems)
    train_transforms, val_transforms = build_transforms(cfg)

    # load data inside process (also avoids pickling big objects)
    mask_paths_df = pd.read_csv(cfg["mask_paths_csv"])
    if cfg["videos_used"] != "everything":
        mask_paths_df = mask_paths_df[mask_paths_df["valid"]]

    # mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(
    #     "/data/nvme1/alyaalmsouti/Lung_Database_Point",
    #     cfg["frames_root"],
    #     regex=False,
    # )
    # mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(r"/z(\d+)/", r"/Z\1/", regex=True)
    mask_paths_df["patient"] = (
        mask_paths_df["patient_zone_id"]
        .astype(str)
        .str.split("_")
        .str[:-1]
        .str.join("_")
    )
    patients = mask_paths_df["patient"].unique()

    splits_csv = pd.read_csv(cfg["splits_dir"])
    all_val_set_ids = splits_csv[splits_csv["split"] == fold]["Patient_ID"].tolist()
    val_set_ids = [p for p in all_val_set_ids if p in patients]
    train_set_ids = [p for p in patients if p not in val_set_ids]
    print(val_set_ids)
    # print("RMOVE HERE ALSO")
    # val_set_ids = val_set_ids[:2]
    # train_set_ids = train_set_ids[:2]
    cfg_local = dict(cfg)
    cfg_local["device"] = str(device)

    train_one_fold(
        train_set_ids=train_set_ids,
        val_set_ids=val_set_ids,
        mask_paths_df=mask_paths_df,
        train_transforms=train_transforms,
        val_transforms=val_transforms,
        run_name=run_name,
        exp_name=exp_name,   # same folder for all folds
        cfg=cfg_local,
        device=device,
        fold=fold,
    )


def fold_worker(gpu_id: int, fold_queue: mp.Queue, cfg: Dict[str, Any], run_name: str, exp_name: str):
    while True:
        try:
            fold = fold_queue.get_nowait()
        except Empty:
            return
        _run_fold(fold=fold, gpu_id=gpu_id, cfg=cfg, run_name=run_name, exp_name=exp_name)


# =========================
# Main
# =========================

def main():
    cfg = CFG
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"dae_hmbd51_pretrained_block11{timestamp}"

    # print("REMEBER TO CHANGE RUN NAME")
    # run_name = f'dae_softened_block_7_with_cls_hmbd4{timestamp}'
    exp_name = run_name

    # resume_path = '/home/alyaalmsouti/VideoWise/checkpoints/dae_20260109_220615/fold_1/last.pt'
    # run_name = 'dae_20260109_220615'
    # fold_number = resume_path.split("fold_")[1].split("/")[0]
    # fold_number = int(fold_number)

    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    print(f"Using device: {device}")

    # datasets / loaders
    train_transforms = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
            T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.75, 1.0))], p=0.25),
            T.RandomHorizontalFlip(0.5),
            T.RandomApply([T.RandomRotation(degrees=10)], p=0.25),
            T.ToTensor(),
            # T.Lambda(lambda x: add_speckle_noise(x) if random.random() < 0.8 else x),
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
    mask_paths_df = pd.read_csv(cfg["mask_paths_csv"])
    if cfg['videos_used'] != "everything":
        mask_paths_df = mask_paths_df[mask_paths_df['valid']]
    
    mask_paths_df['mask_path'] = mask_paths_df['mask_path'].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point",
        cfg['frames_root'],
        regex=False
    )
    mask_paths_df['mask_path'] = mask_paths_df['mask_path'].str.replace(
        r"/z(\d+)/", r"/Z\1/", regex=True
    )
    mask_paths_df["patient"] = (
        mask_paths_df["patient_zone_id"]
        .astype(str)
        .str.split("_")
        .str[:-1]
        .str.join("_")
    )


    patients = mask_paths_df["patient"].unique()

    # Saving config
    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")

    splits_csv = pd.read_csv(cfg['splits_dir'])
    folds = len(splits_csv['split'].unique())

    # print("RUN ONLY Third FOLD")
    # fold_list = [3]
    fold_list = range(folds)
    for fold in fold_list:
        print('FOLD', fold)
        # train_set_ids = mask_paths_df.iloc[train_idx]["patient"].unique().tolist()
        # val_set_ids   = mask_paths_df.iloc[val_idx]["patient"].unique().tolist()

        all_val_set_ids = splits_csv[splits_csv['split']==fold]['Patient_ID'].tolist()
        val_set_ids = [patient for patient in all_val_set_ids if patient in patients]

        train_set_ids = [patient for patient in patients if patient not in val_set_ids]
        # print("ReMOVE HERE ALSO")
        # val_set_ids = val_set_ids[:2]
        # train_set_ids = train_set_ids[:2]
        train_one_fold(train_set_ids, val_set_ids, mask_paths_df, train_transforms, val_transforms, run_name, exp_name,cfg, device, fold, None)


def main_parallel():
    cfg = CFG

    # one shared experiment name for all folds
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    exp_name = f"dae_hmd51_base_pretrained_{timestamp}"
    run_name = exp_name
    

    set_seed(cfg["seed"])
    print(f"Using CUDA: {torch.cuda.is_available()}")

    # save config once (shared)
    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")

    # discover folds (only for count)
    splits_csv = pd.read_csv(cfg["splits_dir"])
    folds = int(splits_csv["split"].nunique())

    # queue folds
    fold_queue = mp.Queue()
    for fold in range(0, folds):
        fold_queue.put(fold)

    # spawn 1 worker per GPU
    gpu_ids = [2, 3]  # adjust if needed
    procs = []
    for gpu_id in gpu_ids:
        p = mp.Process(
            target=fold_worker,
            args=(gpu_id, fold_queue, cfg, run_name, exp_name),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()

if __name__ == "__main__":
    # import multiprocessing as mp
    # mp.set_start_method("spawn", force=True)
    # main_parallel()
    main()