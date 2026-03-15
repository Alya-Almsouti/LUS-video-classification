# same as main baseline but with mask loss (without the frames thingy - majority vote)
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
from video_datasets.dataset import GroupedVideoDataset, collate_videos, FixedMixStratifiedBatchSampler
from video_datasets.frame_dataset import FrameDataset
from models.model_baseline import Baseline
import torch.nn.functional as F

# =========================
# Config
# =========================
# torch.autograd.set_detect_anomaly(True)
from types import MethodType
from utils.train import configure_mask_df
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
    dataset_root_dir="/l/users/alya.almsouti/"
    base_checkpoints_path = '/l/users/alya.almsouti/'

elif MACHINE == "machine108":
    # state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
    save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
    dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"
    base_checkpoints_path =''

CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "baselines", 

    "backbone":"vit_tiny",
    "video_aggregator": "transformer",
    "hierarchical" : None,
    # "hierarchical" : {"alpha_binary":2, "alpha_subtype":1},
    "use_masks_loss": {
        "enabled": True,
        "weight": 2.0,
        "heads": (0, 1, 2),
        "block_index": 11,
        "smoothing_eps": 0.1,
        "patch_to_patch_loss": False,
    },
    "mask_paths_csv_path": f"{dataset_root_dir}masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv",

    # "resume" : f"{save_dir}/binary_baselines_usfm_transformer",
    # "resume_run_id":"36gmxcux",
    # data
    # "splits_dir":f'{dataset_root_dir}consolidations_vs_not',
    "splits_dir":f'{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes',
    "frames_root":f'{dataset_root_dir}/Lung_Database_Frames',

    "n_splits" : 5,
    "img_size": 224,
    "num_classes":4,

    "equal_batches":False,
    "target_per_epoch":200,
    "max_len" : 150,
    "batch_size": 2,
    "frame_batch_size":64,

    # training
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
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
}

# define global critertion if hierarchical
if CFG['hierarchical'] is not None:
    binary_criterion, subtype_criterion = None, None

WANDB_KEYS = ["backbone","video_aggregator","equal_batches", "hierarchical"]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}


def enable_attn_capture(model, block_i: int, patch_to_patch_loss: bool = True):
    """
    Monkey-patch timm Attention.forward in block_i to store attention.

    If patch_to_patch_loss is True:
        model.blocks[block_i].attn.last_attn      # [B, H, N, N]

    If patch_to_patch_loss is False:
        model.blocks[block_i].attn.last_attn_cls  # [B, H, N-1]
    """
    attn = model.blocks[block_i].attn

    def forward_with_capture(self, x):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn_weights = q @ k.transpose(-2, -1)
        attn_weights = attn_weights.softmax(dim=-1)

        if patch_to_patch_loss:
            self.last_attn = attn_weights
        else:
            self.last_attn_cls = attn_weights[:, :, 0, 1:].contiguous()

        attn_weights = self.attn_drop(attn_weights)
        x = attn_weights @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    attn.forward = MethodType(forward_with_capture, attn)
    return model


def attn_multihead_side_dilation_loss_cls_only(
    cls_attn,            # (B,H,196)
    masks,               # (B,1,224,224)
    heads=(0, 1, 2, 3),
    dilate_every=2,
    thr=0.1,
    eps=0.1,
):
    device = cls_attn.device
    B, H, P = cls_attn.shape
    assert P == 14 * 14, f"Expected 196 patches, got {P}"

    m14 = F.avg_pool2d(masks.to(device).float(), 16, 16)   # (B,1,14,14)
    base = (m14 > thr).float()

    ones33 = torch.ones(1, 1, 3, 3, device=device)

    def dilate8(x):
        return (F.conv2d((x > 0).float(), ones33, padding=1) > 0).float()

    k = 9
    c = torch.arange(k, device=device) - k // 2
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    sigma_y, sigma_x = 3.0, 1.0
    ker = torch.exp(-(xx ** 2) / (2 * sigma_x ** 2) - (yy ** 2) / (2 * sigma_y ** 2))
    ker = (ker / ker.max())[None, None]

    def blur01(mask14):
        soft = F.conv2d(mask14.float(), ker, padding=k // 2)
        soft = soft / soft.amax(dim=(-1, -2), keepdim=True).clamp_min(1e-6)
        return soft

    losses = []
    cur = base
    for idx, head_idx in enumerate(heads):
        if idx != 0 and idx % dilate_every == 0:
            cur = dilate8(cur)

        soft = blur01(cur)
        v = soft.flatten(2).squeeze(1)

        target = v * (1.0 - eps) + eps / float(P)
        target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        a = cls_attn[:, head_idx, :].clamp(1e-6, 1 - 1e-6)
        a = a / a.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        losses.append(F.kl_div(a.log(), target, reduction="batchmean"))

    return torch.stack(losses).mean()


def compute_mask_loss_from_batch(model, masks, cfg):
    """
    masks: (B,T,1,224,224)
    uses captured attention from model.image_encoder.blocks[block_idx].attn
    """
    mask_cfg = cfg.get("use_masks_loss", None)
    if (mask_cfg is None) or (not mask_cfg.get("enabled", False)):
        return None, 0

    B, T, _, Hm, Wm = masks.shape
    masks_flat = masks.view(B * T, 1, Hm, Wm)

    m14 = F.avg_pool2d(masks_flat.float(), 16, 16)
    has_fg = (m14.amax(dim=(-1, -2)).squeeze(1) > 0)
    n_selected = int(has_fg.sum().item())

    if n_selected == 0:
        return None, 0

    block_idx = mask_cfg["block_index"]
    patch2patch = mask_cfg.get("patch_to_patch_loss", False)

    if patch2patch:
        raise NotImplementedError("patch_to_patch_loss=True is not wired in this adaptation.")

    cls_attn_all = model.image_encoder.blocks[block_idx].attn.last_attn_cls  # (B*T,H,196)
    cls_attn_sel = cls_attn_all[has_fg]
    masks_sel = masks_flat[has_fg].float()

    loss_attn = attn_multihead_side_dilation_loss_cls_only(
        cls_attn=cls_attn_sel,
        masks=masks_sel,
        heads=mask_cfg["heads"],
        eps=mask_cfg["smoothing_eps"],
    )
    return loss_attn, n_selected


def get_hierarchical_loss_and_pred(out, labels, cfg):
    logits_binary, logits_subtype = out  # (B, 2), (B, 3)
    # binary target: 0 = healthy, 1 = unhealthy
    is_unhealthy = (labels != 0).long()
    # is_unhealthy has 0 when label is 0 and 1 when label is otherwise
    loss_binary = binary_criterion(logits_binary, is_unhealthy)
    # subtype loss only on unhealthy samples
    mask_unhealthy = is_unhealthy == 1
    if mask_unhealthy.any():
        subtype_labels = labels[mask_unhealthy] - 1  # 1,2,3 -> 0,1,2
        loss_subtype = subtype_criterion(
            logits_subtype[mask_unhealthy], subtype_labels
        )
    else:
        loss_subtype = torch.tensor(0.0, device=labels.device)
    alpha_binary, alpha_subtype = cfg["hierarchical"]["alpha_binary"], cfg["hierarchical"]["alpha_subtype"]
    loss = alpha_binary*loss_binary + alpha_subtype * loss_subtype

    with torch.no_grad():
        pred_binary = logits_binary.argmax(dim=1)   # 0 or 1
        pred_subtype = logits_subtype.argmax(dim=1) # 0,1,2
        preds = torch.where(
            pred_binary == 0,
            torch.zeros_like(pred_binary),  # healthy -> 0
            pred_subtype + 1                # unhealthy -> 1,2,3
        )
    return loss, preds


# =========================
# Train / Val loops
# =========================
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, cfg):
    model.train()
    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_mask = 0.0
    total_samples = 0
    total_selected = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Train", leave=False)

    use_mask_loss = (
        cfg.get("use_masks_loss") is not None
        and cfg["use_masks_loss"].get("enabled", False)
        and cfg["video_aggregator"] != "majority_vote"
    )

    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        masks = None
        if use_mask_loss:
            masks = batch[5].to(device, non_blocking=True)   # (B,T,1,224,224)

        assert torch.isfinite(images).all(), "NaN/Inf in images"
        assert 0 <= labels.min() and labels.max() < cfg["num_classes"]

        optimizer.zero_grad(set_to_none=True)

        logits = model(images, attn_mask)

        if cfg['hierarchical'] is not None:
            cls_loss, preds = get_hierarchical_loss_and_pred(logits, labels, cfg)
        else:
            cls_loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)

        loss = cls_loss

        if use_mask_loss:
            loss_attn, n_selected = compute_mask_loss_from_batch(model, masks, cfg)
            if loss_attn is not None:
                loss = loss + cfg["use_masks_loss"]["weight"] * loss_attn
                total_loss_mask += loss_attn.item() * n_selected
                total_selected += n_selected

        if not torch.isfinite(loss):
            print("Non-finite loss! Check class weights, logits, and mask-attention loss.")
            raise SystemExit

        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_cls += cls_loss.item() * bs
        total_samples += bs

        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

        if step % cfg["print_every"] == 0:
            pbar.set_postfix({
                "loss": f"{total_loss / max(1, total_samples):.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

    if scheduler is not None:
        scheduler.step()

    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN TRAIN] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN TRAIN] predictions: ', [all_preds[i] for i in indices])
    print('[IN TRAIN] labels: ', [all_labels[i] for i in indices])

    epoch_loss = total_loss / max(1, total_samples)
    epoch_loss_cls = total_loss_cls / max(1, total_samples)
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

    if use_mask_loss:
        out["loss_mask"] = total_loss_mask / max(1, total_selected)

    return out


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, cfg):
    model.eval()
    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_mask = 0.0
    total_samples = 0
    total_selected = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Val", leave=False)

    use_mask_loss = (
        cfg.get("use_masks_loss") is not None
        and cfg["use_masks_loss"].get("enabled", False)
        and cfg["video_aggregator"] != "majority_vote"
    )

    for batch in pbar:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        masks = None
        if use_mask_loss:
            masks = batch[5].to(device, non_blocking=True)

        logits = model(images, attn_mask)

        if cfg['hierarchical'] is not None:
            cls_loss, preds = get_hierarchical_loss_and_pred(logits, labels, cfg)
        else:
            cls_loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)

        loss = cls_loss

        if use_mask_loss:
            loss_attn, n_selected = compute_mask_loss_from_batch(model, masks, cfg)
            if loss_attn is not None:
                loss = loss + cfg["use_masks_loss"]["weight"] * loss_attn
                total_loss_mask += loss_attn.item() * n_selected
                total_selected += n_selected

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_cls += cls_loss.item() * bs
        total_samples += bs

        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = total_loss / max(1, total_samples)
    epoch_loss_cls = total_loss_cls / max(1, total_samples)

    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN VAL] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN VAL] predictions: ', [all_preds[i] for i in indices])
    print('[IN VAL] labels: ', [all_labels[i] for i in indices])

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

    if use_mask_loss:
        out["loss_mask"] = total_loss_mask / max(1, total_selected)

    return out
# =========================
# Helpers
# =========================

def getDataLoaders(train_set, val_set, cfg):
    if cfg['equal_batches']:
        per_batch = cfg['batch_size'] // cfg['num_classes']
        batch_sampler = FixedMixStratifiedBatchSampler(
            labels=train_set.labels, num_classes=cfg['num_classes'],
            per_batch=per_batch, target=cfg['target_per_epoch'],
            window_class=0, shuffle_within=True, seed=cfg['seed']
        )
        train_loader = DataLoader(
            train_set,
            batch_sampler=batch_sampler,  
            collate_fn=collate_videos,
            num_workers=cfg['num_workers'],
            pin_memory=True,
            drop_last=False,
        )
    else:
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
    run_name = f"mask_loss_f{cfg['use_masks_loss']['enabled']}_{cfg['backbone']}_{cfg['video_aggregator']}"
    if cfg['equal_batches']:
        run_name = run_name + '_equalbatches_2'
    if cfg['hierarchical'] is not None:
        run_name = run_name + '_hierarchical'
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

    # load mask loss:
    use_mask_loss = (
        cfg.get("use_masks_loss") is not None
        and cfg["use_masks_loss"].get("enabled", False)
    )

    mask_paths_df = None
    if use_mask_loss:
        mask_paths_df = configure_mask_df(cfg)

    # get 5 cross fold information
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
        cfg['hierarchical'] = None
        print(f"Resuming from: {resume_path} fold: {start_fold} with runname: {run_name} and resume_run id: {cfg['resume_run_id']}" )

    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")

    best_val_metrics, corresponding_train_metrics = {}, {}

    for fold in range(start_fold, cfg["n_splits"]):
        train_set_ids = csv_file[csv_file['split'] != fold]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == fold]['Patient_ID'].tolist()
        print('val_set_ids', val_set_ids)
    
        train_set = GroupedVideoDataset(
            cfg["frames_root"],
            train_set_ids,
            labels_df,
            cfg["max_len"],
            cfg['num_classes'],
            transform=train_transforms,
            masks=use_mask_loss,
            masks_df=mask_paths_df if use_mask_loss else None,
        )

        val_set = GroupedVideoDataset(
            cfg["frames_root"],
            val_set_ids,
            labels_df,
            cfg["max_len"],
            cfg['num_classes'],
            transform=val_transforms,
            masks=use_mask_loss,
            masks_df=mask_paths_df if use_mask_loss else None,
        )

        print('Train and Val set sizes', len(train_set), len(val_set))
        train_loader, val_loader = getDataLoaders(train_set, val_set, cfg)
        
        # model
        model = Baseline(num_classes=cfg['num_classes'], backbone=cfg['backbone'], video_aggregator=cfg['video_aggregator'], hierarchical=cfg['hierarchical'])
        
        # enable attention capture for mask loss if needed
        if use_mask_loss:
            if cfg["backbone"] not in ["vit_small", "vit_tiny"]:
                raise ValueError("Mask loss currently expects a ViT backbone.")

            if cfg["video_aggregator"] == "majority_vote":
                print("Mask loss is enabled in config, but majority_vote path is not wired for mask training. Skipping.")
            else:
                enable_attn_capture(
                    model.image_encoder,
                    cfg["use_masks_loss"]["block_index"],
                    cfg["use_masks_loss"].get("patch_to_patch_loss", False),
                )
                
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
        print("present_classes", present_classes)
        # expand to full length = num_classes; set 0 for absent classes
        full_weights = np.zeros(cfg["num_classes"], dtype=np.float32)
        full_weights[present_classes] = cw_present.astype(np.float32)

        class_weights = full_weights.tolist()
        class_weights_tensor = torch.tensor(full_weights, dtype=torch.float32, device=device)
        print(f"Computed class weights: {class_weights}")

        if cfg['equal_batches']:
            criterion = nn.CrossEntropyLoss(label_smoothing = cfg['label_smoothing'])
        else:
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing = cfg['label_smoothing'])

        if cfg['hierarchical']:
            global binary_criterion, subtype_criterion
            if cfg['equal_batches']:
                class_weights_tensor = torch.full((cfg["num_classes"],), 1.0, device=device)
            binary_weight = torch.stack([class_weights_tensor[0], class_weights_tensor[1:].mean()])
            binary_criterion = nn.CrossEntropyLoss(weight = binary_weight, label_smoothing = cfg['label_smoothing'])

            subtype_weight = class_weights_tensor[1:]
            subtype_criterion = nn.CrossEntropyLoss(weight = subtype_weight, label_smoothing = cfg['label_smoothing'])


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
            print("LOADED MODEL AND ENABLEDE PARTIAL FINETUNING")
            if start_epoch >=  cfg['probing_epochs']:
                print("INSIDE")
                model.enable_partial_fituning()
            resume_path = None

        for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
            print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[1]['lr']:.2e})")

            start = time.time()


            train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, cfg)
            val_metrics = validate_one_epoch(model, val_loader, val_criterion, device, cfg)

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
