import os
import time
import random
from pathlib import Path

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
from video_datasets.dataset import GroupedVideoDataset, collate_videos, FixedMixStratifiedBatchSampler
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from utils.train import configure_mask_df
from models.autoencoder_downstream import DAE_Downstream
from models.vit_autoencoder import enable_attn_capture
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

CFG = {
    "use_wandb": False,
    "project": "maskloss_multitask", 
    "other_classes":False,
    "patch_aggregation" : "cls",
    "use_masks_loss": {
        "weight": 2.0,
        "heads": (0,1,2),
        "block_index": 11,
        "smoothing_eps": 0.1,
        "soft_loss":True,
        "patch_to_patch_loss":False, #not implemented
        "with_side":False # not implemented
    },

    # "resume" : f"{save_dir}/multitask_withmaskloss_20260313_170223",
    # "resume_run_id":"none",

    "splits_dir":f'{dataset_root_dir}healthy_vs_blines_no_healthy_from_unhealthy/',
    # "splits_dir":f'{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes',
    "frames_root":f'{dataset_root_dir}Lung_Database_Frames',
    "mask_paths_csv_path": f"{dataset_root_dir}masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv",
    # "splits_dir":f'/home/alya.almsouti/.cache/kagglehub/',
    # "frames_root":f'',
    # "mask_paths_csv_path": f"/home/alya.almsouti/.cache/kagglehub/mask_folder_paths.csv",
    "model_cfg":{"use_imagenet_pretrained_weights":True,"encoder":{"patch_size": 16,"embed_dim":384, "depth":12, "num_heads":6, "mlp_ratio": 4.0}, "decoder":{"embed_dim":384, "depth":8, "num_heads":6}},
    "n_splits" : 5,
    "img_size": 224,
    "num_classes":2,
    "max_len" : 150,
    "batch_size": 1,
    "seg_loss_weight": 0,
    # training
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "epochs": 100,
    "num_workers": 2,
    "learning_rate": 1e-5,
    "backbone_learning_rate": 5e-6,
    "weight_decay": 0.01,

    "freeze_backbone":-13,
    "probing_epochs" : 3,

    "seed": 42,
    "print_every": 50,
    "patience": 50,      
    "optimizer": "adamw",  

    "label_smoothing":0.1,

    "embedding_dim": 512,
    "save_dir": save_dir,

}


WANDB_KEYS = ["encoder","video_aggregator","seg_loss_weight"]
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

    for i in range(len(heats)):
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


def attn_multihead_side_dilation_loss_cls_only(
    cls_attn,            # (B,H,196)   already CLS->patches
    masks,               # (B,1,224,224)
    heads=(0,1,2,3),
    dilate_every=2,
    thr=0.1,
    eps=0.1,
):
    device = cls_attn.device
    B, H, P = cls_attn.shape  # P should be 196
    assert P == 14 * 14

    # ---- 14x14 base ----
    m14 = F.avg_pool2d(masks.to(device).float(), 16, 16)   # (B,1,14,14)
    base = (m14 > thr).float()                             # (B,1,14,14)

    # ---- one-step 8-neighborhood dilation ----
    ones33 = torch.ones(1, 1, 3, 3, device=device)
    def dilate8(x):
        return (F.conv2d((x > 0).float(), ones33, padding=1) > 0).float()

    # ---- gaussian kernel precompute inside (simple) ----
    # If you want even faster: precompute once globally and reuse.
    k = 9
    c = torch.arange(k, device=device) - k // 2
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    sigma_y, sigma_x = 3.0, 1.0
    ker = torch.exp(-(xx**2)/(2*sigma_x**2) - (yy**2)/(2*sigma_y**2))
    ker = (ker / ker.max())[None, None]  # (1,1,k,k)

    def blur01(mask14):
        soft = F.conv2d(mask14.float(), ker, padding=k // 2)
        soft = soft / soft.amax(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        return soft

    losses = []
    cur = base
    for idx, head_idx in enumerate(heads):
        if idx != 0 and idx % dilate_every == 0:
            cur = dilate8(cur)

        soft = blur01(cur)                          # (B,1,14,14)
        v = soft.flatten(2).squeeze(1)              # (B,196)

        # target distribution with smoothing
        target = v * (1.0 - eps) + eps / float(P)
        target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # cls_attn already (B,H,196)
        a = cls_attn[:, head_idx, :].clamp(1e-6, 1 - 1e-6)
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        losses.append(F.kl_div(a.log(), target, reduction="batchmean"))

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

        # soft = get_gaussian_blur(cur) * side                # (B,1,14,14)
        soft = get_gaussian_blur(cur)                 # (B,1,14,14)
        v = soft.flatten(2).squeeze(1)                      # (B,196)

        # ---- patch->patch target ----
        # heat = v[:, :, None] * v[:, None, :]                # (B,196,196)
        # heat = heat * (1 - eps) + 0.5 * eps
        # heat_probs = heat / heat.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        # attn_pp = attn_full[:, head_idx, 1:, 1:].clamp(1e-6, 1 - 1e-6)
        # loss_pp = F.kl_div(attn_pp.log(), heat_probs, reduction="batchmean")
        # losses.append(loss_pp)

        # ---- CLS -> patches (ALWAYS ON) ----
        num_patches = v.size(-1)
        target_cls = v * (1.0 - eps) + eps / float(num_patches)
        target_cls = target_cls / target_cls.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        cls_attn = attn_full[:, head_idx, 0, 1:].clamp(1e-6, 1 - 1e-6)
        cls_attn = cls_attn / cls_attn.sum(dim=-1, keepdim=True)
        loss_cls = F.kl_div(cls_attn.log(), target_cls, reduction="batchmean")

        losses.append(loss_cls)        

        # if do_save:
        #     # store ONLY batch element 0, and detach to avoid graph references
        #     vis_heats.append(heat_probs[0].detach().cpu())
        #     vis_attns.append(attn_pp[0].detach().cpu())
        #     vis_heads.append(head_idx)
        
    # if do_save:
    #     tag = f"{prefix}_e{epoch:03d}_s{step:05d}"
    #     maybe_save_attn_vs_heat_6heads(
    #         heats=vis_heats,
    #         attns=vis_attns,
    #         head_ids=vis_heads,
    #         mask_attn_dir=mask_attn_dir,
    #         tag=tag,
    #     )

    return torch.stack(losses).mean()





# =========================
# Train / Val loops
# =========================


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, cfg, epoch, mask_attn_dir):
    model.train()

    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_mask = 0.0

    total_samples = 0
    total_selected = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Train", leave=False)

    for step, batch in enumerate(pbar, 1):
        t0 = time.time()
        images = batch[0].to(device, non_blocking=True)      # (B,T,C,H,W)
        labels = batch[2].to(device, non_blocking=True)      # (B,)
        attn_mask = batch[3].to(device, non_blocking=True)   # (B,T)
        masks = batch[5].to(device, non_blocking=True)       # (B,T,1,224,224)

        optimizer.zero_grad(set_to_none=True)

        # forward
        t1 = time.time()
        _, logits = model(images, attn_mask)                    # (B,num_classes)
        t2 = time.time()
        cls_loss = criterion(logits, labels)

        loss = cls_loss

        # ---- mask attention loss (skip empty) ----
        if cfg["use_masks_loss"] is not None:
            # flatten to (B*T,1,224,224)
            B, T, _, Hm, Wm = masks.shape
            masks_flat = masks.view(B * T, 1, Hm, Wm)

            # pick only frames with non-empty masks
            m14 = F.avg_pool2d(masks_flat.float(), 16, 16)        # (B*T,1,14,14)
            has_fg = (m14.amax(dim=(-1, -2)).squeeze(1) > 0) 
            n_selected = int(has_fg.sum().item())
            

            if n_selected > 0:
                block_idx = cfg["use_masks_loss"]["block_index"]
                patch2patch = cfg["use_masks_loss"].get("patch_to_patch_loss", False)

                if patch2patch:
                    attn_full = model.encoder.blocks[block_idx].attn.last_attn   # (B*T,H,N,N)

                    attn_sel = attn_full[has_fg]
                    masks_sel = masks_flat[has_fg].float()

                    loss_attn = attn_multihead_side_dilation_loss_softened_with_cls(
                        attn_full=attn_sel,
                        masks=masks_sel,
                        heads=cfg["use_masks_loss"]["heads"],
                        eps=cfg["use_masks_loss"]["smoothing_eps"],
                        mask_attn_dir=mask_attn_dir,
                        debug_p=0.01,
                        epoch=epoch,
                        step=step,
                        prefix="train",
                    )
                else:
                    cls_attn_all = model.encoder.blocks[block_idx].attn.last_attn_cls  # (B*T,H,196)
                    cls_attn_sel = cls_attn_all[has_fg]
                    masks_sel = masks_flat[has_fg].float()

                    loss_attn = attn_multihead_side_dilation_loss_cls_only(
                        cls_attn=cls_attn_sel,
                        masks=masks_sel,
                        heads=cfg["use_masks_loss"]["heads"],
                        eps=cfg["use_masks_loss"]["smoothing_eps"],
                    )

                loss = loss + cfg["use_masks_loss"]["weight"] * loss_attn

                total_loss_mask += loss_attn.item() * n_selected
                total_selected += n_selected
        t3 = time.time()
        # backward
        loss.backward()
        optimizer.step()
        t4 = time.time()
        print(f"load {t1-t0:.3f}s | fwd {t2-t1:.3f}s | loss {t3-t2:.3f}s | bwd+opt {t4-t3:.3f}s")
        # bookkeeping
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_cls += cls_loss.item() * bs
        total_samples += bs

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

        if step % cfg["print_every"] == 0:
            pbar.set_postfix({
                "loss": f"{total_loss/total_samples:.4f}",
                "lr": f"{optimizer.param_groups[1]['lr']:.2e}",
            })

    if scheduler is not None:
        scheduler.step()

    epoch_loss = total_loss / total_samples
    epoch_loss_cls = total_loss_cls / total_samples
    m = _metrics_from_preds(all_labels, all_preds, cfg)

    out = {
        "loss": epoch_loss,
        "loss_cls": epoch_loss_cls,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm": m["confusion_matrix_norm"],
    }

    if cfg["use_masks_loss"] is not None:
        out["loss_mask"] = total_loss_mask / max(1, total_selected)

    return out

@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, cfg, epoch, mask_attn_dir):
    model.eval()

    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_mask = 0.0

    total_samples = 0
    total_selected = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Val", leave=False)

    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)
        masks = batch[5].to(device, non_blocking=True)  # (B,T,1,224,224)

        _, logits = model(images, attn_mask)
        cls_loss = criterion(logits, labels)

        loss = cls_loss

        if cfg["use_masks_loss"] is not None:
            B, T, _, Hm, Wm = masks.shape
            masks_flat = masks.view(B * T, 1, Hm, Wm)

            # same cheap 14x14 existence test as in train
            m14 = F.avg_pool2d(masks_flat.float(), 16, 16)          # (B*T,1,14,14)
            has_fg = (m14.amax(dim=(-1, -2)).squeeze(1) > 0)        # (B*T,)
            n_selected = int(has_fg.sum().item())

            if n_selected > 0:
                block_idx = cfg["use_masks_loss"]["block_index"]
                patch2patch = cfg["use_masks_loss"].get("patch_to_patch_loss", False)

                if patch2patch:
                    # full attention matrix path (original behavior)
                    attn_full = model.encoder.blocks[block_idx].attn.last_attn  # (B*T,H,N,N)
                    attn_sel = attn_full[has_fg]
                    masks_sel = masks_flat[has_fg].float()

                    loss_attn = attn_multihead_side_dilation_loss_softened_with_cls(
                        attn_full=attn_sel,
                        masks=masks_sel,
                        heads=cfg["use_masks_loss"]["heads"],
                        eps=cfg["use_masks_loss"]["smoothing_eps"],
                        mask_attn_dir=mask_attn_dir,
                        debug_p=0.5,
                        epoch=epoch,
                        step=step,
                        prefix="val",
                    )
                else:
                    # fast CLS-only path
                    cls_attn_all = model.encoder.blocks[block_idx].attn.last_attn_cls  # (B*T,H,196)
                    cls_attn_sel = cls_attn_all[has_fg]
                    masks_sel = masks_flat[has_fg].float()

                    loss_attn = attn_multihead_side_dilation_loss_cls_only(
                        cls_attn=cls_attn_sel,
                        masks=masks_sel,
                        heads=cfg["use_masks_loss"]["heads"],
                        eps=cfg["use_masks_loss"]["smoothing_eps"],
                    )

                loss = loss + cfg["use_masks_loss"]["weight"] * loss_attn

                total_loss_mask += loss_attn.item() * n_selected
                total_selected += n_selected

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_cls += cls_loss.item() * bs
        total_samples += bs

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = total_loss / total_samples
    epoch_loss_cls = total_loss_cls / total_samples
    m = _metrics_from_preds(all_labels, all_preds, cfg)

    out = {
        "loss": epoch_loss,
        "loss_cls": epoch_loss_cls,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm": m["confusion_matrix_norm"],
    }

    if cfg["use_masks_loss"] is not None:
        out["loss_mask"] = total_loss_mask / max(1, total_selected)

    return out

# =========================
# Helpers
# =========================

def getDataLoaders(train_set, val_set, cfg):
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

    return train_loader, val_loader


# =========================
# Main
# =========================
def main():
    cfg = CFG
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"multitask_withmaskloss_{timestamp}"
    resume_path = cfg.get("resume")
    if resume_path:
        run_name = cfg["resume"].split('/')[-1]

    exp_name = run_name

    mask_attn_dir = os.path.join(cfg["save_dir"], exp_name, "attn_debug")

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
    mask_paths_df = configure_mask_df(cfg)
    labels_csv_path = os.path.join(cfg["splits_dir"], 'data_patient_zone_with_labels.csv')
    if cfg['other_classes']:
        csv_file_path = os.path.join(cfg["splits_dir"], 'splits_42.csv')
    else:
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
        cfg['frames_root'] = cfg['frames_root'].replace('home', 'data')
        cfg['mask_paths_csv_path'] = cfg['mask_paths_csv_path'].replace('home', 'data')
        cfg['splits_dir'] = cfg['splits_dir'].replace('home', 'data')
        print(f"Resuming from: {resume_path} fold: {start_fold} with runname: {run_name} and resume_run id: {cfg['resume_run_id']}" )

    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")

    best_val_metrics, corresponding_train_metrics = {}, {}
    start_fold = 2
    print(f"Starting training from fold {start_fold} out of {cfg['n_splits']} folds.")
    for fold in range(start_fold, cfg["n_splits"]):
        train_set_ids = csv_file[csv_file['split'] != fold]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == fold]['Patient_ID'].tolist()
        
        train_set = GroupedVideoDataset(cfg["frames_root"],train_set_ids,labels_df,cfg["max_len"],cfg['num_classes'], transform=train_transforms, masks=True, masks_df=mask_paths_df)
        val_set = GroupedVideoDataset(cfg["frames_root"],val_set_ids,labels_df,cfg["max_len"],cfg['num_classes'],transform=val_transforms,masks=True, masks_df=mask_paths_df)


        print('Train and Val set sizes', len(train_set), len(val_set))
        train_loader, val_loader = getDataLoaders(train_set, val_set, cfg)
        
        # model
        model  = DAE_Downstream(encoder_model_cfg=cfg["model_cfg"],
                               embedding_dim=cfg["embedding_dim"],
                               num_classes=cfg["num_classes"],
                               img_size=cfg["img_size"],
                               freeze_backbone=cfg["freeze_backbone"],
                               patch_agg=cfg["patch_aggregation"])
        if cfg['use_masks_loss'] is not None:
            patch_to_patch = cfg['use_masks_loss'].get("patch_to_patch_loss", False)
            enable_attn_capture(model.encoder, cfg['use_masks_loss']['block_index'], patch_to_patch)
        model.to(device)
        print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")

        # loss / optimizer
        labels = train_set.labels
        
        present_classes = np.unique(labels)
        # print('number or present classes:', present_classes)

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
        bb_params = list(model.encoder.parameters())
        rest_params = [p for n, p in model.named_parameters()
                       if not n.startswith("encoder")]
        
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
            if start_epoch >=  cfg['probing_epochs']:
                print("INSIDE")
                model.enable_full_finetuning()
            resume_path = None

        for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
            print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[1]['lr']:.2e})")

            start = time.time()

            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, cfg, epoch, mask_attn_dir)
            val_metrics   = validate_one_epoch(model, val_loader, val_criterion, device, cfg, epoch, mask_attn_dir)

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
            
            last_path, best_path = save_checkpoint(state, is_best, cfg["save_dir"],fold, exp_name,val_metrics,train_metrics,cfg["num_classes"], epoch_pass)


            if epoch == cfg['probing_epochs']:
                model.enable_full_finetuning()
                optimizer.param_groups[0]["lr"] = cfg["backbone_learning_rate"]
                # redefine scheduler 
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=cfg["epochs"] - epoch,
                    eta_min=cfg["learning_rate"] * 0.1,
                )

                print(f"Enabled finetunning for backbone:, Trainable params: {count_trainable_params(model)/1e6:.2f}M")
            
            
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
