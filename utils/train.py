import torch 
import random
import torch.nn as nn
import os
import pandas as pd
from tqdm import tqdm
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader
from video_datasets.dataset import collate_videos, FixedMixStratifiedBatchSampler
import torch.optim as optim
from utils.core import _metrics_from_preds
# ---- segmentation helpers ----
_bce_loss = nn.BCEWithLogitsLoss()
_dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

def segmentation_loss_fn(logits, masks):
    return 0.5 * _bce_loss(logits, masks) + 0.5 * _dice_loss(logits, masks)

def dice_score(preds, targets, eps=1e-7):
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    return ((2 * intersection + eps) / (union + eps)).mean()

def segmentation_loss_skip_empty(seg_logits, seg_target):
    B, T = seg_logits.shape[0], seg_logits.shape[1]

    pred_flat = seg_logits.reshape(B * T, seg_logits.shape[2], seg_logits.shape[3], seg_logits.shape[4])
    tgt_flat  = seg_target.reshape(B * T, seg_target.shape[2], seg_target.shape[3], seg_target.shape[4])

    has_foreground = tgt_flat.view(B * T, -1).sum(dim=1) > 0
    n_selected = int(has_foreground.sum().item())

    if n_selected == 0:
        device = pred_flat.device
        return torch.tensor(0.0, device=device, requires_grad=True), 0, 0

    pred_sel = pred_flat[has_foreground]
    tgt_sel = tgt_flat[has_foreground].float().to(pred_sel.device)

    seg_loss = segmentation_loss_fn(pred_sel, tgt_sel)

    probs_sel = torch.sigmoid(pred_sel)
    preds_sel = (probs_sel > 0.5).float()
    batch_dice = dice_score(preds_sel, tgt_sel).item()

    return seg_loss, n_selected, batch_dice

# ---- epoch loops ----
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, cfg):
    use_segmentation = cfg["seg_loss_weight"] > 0
    model.train()
    total_loss = 0.0
    total_loss_cls = 0.0
    total_loss_seg = 0.0

    total_samples = 0
    total_samples_seg = 0

    all_preds, all_labels = [], []
    total_dice = 0.0

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        seg_logits, logits = model(images, attn_mask)
        cls_loss = criterion(logits, labels)

        if use_segmentation:
            seg_masks = batch[5]
            seg_loss, n_selected, dice = segmentation_loss_skip_empty(seg_logits, seg_masks)
            loss = cls_loss + cfg["seg_loss_weight"] * seg_loss
            total_loss_seg += seg_loss.item() * n_selected
            total_dice += dice * n_selected
            total_samples_seg += n_selected
        else:
            loss = cls_loss
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_cls += cls_loss.item() * bs
        total_samples += bs
        
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

        if step % 50 == 0:
            pbar.set_postfix({"loss": f"{total_loss/total_samples:.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

    if scheduler is not None:
        scheduler.step()

    epoch_loss = total_loss / max(1, total_samples)
    epoch_loss_cls = total_loss_cls / max(1, total_samples)
    m = _metrics_from_preds(all_labels, all_preds, cfg)

    to_return_dict = {
        "loss": epoch_loss,
        "loss_cls": epoch_loss_cls,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm": m["confusion_matrix_norm"],
    }

    if use_segmentation:
        epoch_loss_seg = total_loss_seg / max(1, total_samples_seg)
        avg_dice = total_dice / max(1, total_samples_seg)
        to_return_dict['dice_score'] = avg_dice
        to_return_dict['loss_seg'] = epoch_loss_seg

    return to_return_dict

@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, cfg):
    use_segmentation = cfg["seg_loss_weight"] > 0
    model.eval()
    total_loss = 0.0
    total_loss_seg = 0.0
    total_loss_cls = 0.0

    total_samples = 0
    total_samples_seg = 0

    all_preds, all_labels = [], []
    total_dice = 0.0

    pbar = tqdm(loader, desc="Val", leave=False)
    for batch in pbar:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        seg_logits, logits = model(images, attn_mask)
        cls_loss = criterion(logits, labels)

        if use_segmentation:
            seg_masks = batch[5]
            seg_loss, n_selected, dice = segmentation_loss_skip_empty(seg_logits, seg_masks)
            loss = cls_loss + cfg["seg_loss_weight"] * seg_loss
            total_loss_seg += seg_loss.item() * n_selected
            total_dice += dice * n_selected
            total_samples_seg += n_selected
        else:
            loss = cls_loss

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_cls += cls_loss.item() * bs
        total_samples += bs

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = total_loss / max(1, total_samples)
    epoch_loss_cls = total_loss_cls / max(1, total_samples)
    m = _metrics_from_preds(all_labels, all_preds, cfg)

    to_return_dict = {
        "loss": epoch_loss,
        "loss_cls": epoch_loss_cls,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm": m["confusion_matrix_norm"],
    }

    if use_segmentation:
        epoch_loss_seg = total_loss_seg / max(1, total_samples_seg)
        avg_dice = total_dice / max(1, total_samples_seg)
        to_return_dict['dice_score'] = avg_dice
        to_return_dict['loss_seg'] = epoch_loss_seg

    return to_return_dict

# ---- data loading ----
def build_loaders(train_set, val_set, cfg):
    if cfg["equal_batches"]:
        per_batch = cfg["batch_size"] // cfg["num_classes"]
        batch_sampler = FixedMixStratifiedBatchSampler(
            labels=train_set.labels,
            num_classes=cfg["num_classes"],
            per_batch=per_batch,
            target=cfg["target_per_epoch"],
            window_class=0,
            shuffle_within=True,
            seed=cfg["seed"],
        )
        train_loader = DataLoader(
            train_set,
            batch_sampler=batch_sampler,
            collate_fn=collate_videos,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=cfg["batch_size"],
            shuffle=True,
            collate_fn=collate_videos,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            drop_last=False,
        )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        collate_fn=collate_videos,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader

def configure_mask_df(cfg):
    mask_paths_df = pd.read_csv(cfg["mask_paths_csv_path"])
    mask_paths_df = mask_paths_df[mask_paths_df["valid"]]
    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point", cfg["frames_root"], regex=False
    )
    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(r"/z(\d+)/", r"/Z\1/", regex=True)
    mask_paths_df["mask_number"] = (
        mask_paths_df["mask_path"].str.split("/").str[-1].str.split(".").str[0].astype(int)
    )
    return mask_paths_df

# ---- optimzer and scheduelr ----
def build_optimizer(model, cfg):
    bb_params = list(model.seg_model.encoder.parameters())
    rest_params = [p for n, p in model.named_parameters() if not n.startswith("seg_model.encoder")]

    backbone_lr = cfg["backbone_learning_rate"] if cfg["freeze_backbone"] == 0 else 0.0

    param_groups = [
        {"params": bb_params, "lr": backbone_lr, "weight_decay": cfg["weight_decay"]},
        {"params": rest_params, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]},
    ]

    opt_name = cfg.get("optimizer", "adamw").lower()
    if opt_name == "sgd":
        return optim.SGD(
            param_groups,
            momentum=cfg.get("momentum", 0.9),
            nesterov=cfg.get("nesterov", True),
        )
    if opt_name == "adamw":
        return optim.AdamW(param_groups)

    raise ValueError(f"Unknown optimizer: {opt_name}")

    bb_params = list(model.seg_model.encoder.parameters())
    rest_params = [p for n, p in model.named_parameters() if not n.startswith("seg_model.encoder")]

    backbone_lr = cfg["backbone_learning_rate"] if cfg["freeze_backbone"] == 0 else 0.0

    param_groups = [
        {"params": bb_params, "lr": backbone_lr, "weight_decay": cfg["weight_decay"]},
        {"params": rest_params, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]},
    ]

    opt_name = cfg.get("optimizer", "adamw").lower()
    if opt_name == "sgd":
        return optim.SGD(
            param_groups,
            momentum=cfg.get("momentum", 0.9),
            nesterov=cfg.get("nesterov", True),
        )
    if opt_name == "adamw":
        return optim.AdamW(param_groups)

    raise ValueError(f"Unknown optimizer: {opt_name}")

def build_scheduler(optimizer, cfg):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["epochs"],
        eta_min=cfg["learning_rate"] * 0.1,
    )

