import os
import time
import random
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
import wandb
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import pandas as pd
from torchvision import transforms as T
import re
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix
from datetime import datetime
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
import json
# --- your modules ---
from dataset import GroupedVideoDataset, collate_videos,FixedMixStratifiedBatchSampler
from models.model_vit import HicoTransfromer 
from models.model import Hico1DCNN
from models.model_vit_radon import HicoTransfromerRadon
import torch.nn.functional as F

# =========================
# Config
# =========================
torch.autograd.set_detect_anomaly(True)

from dotenv import load_dotenv
load_dotenv()
HPC = os.getenv("HPC")
print("HPXL", type(HPC), HPC)
state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
# print('CHANGE STATE DICT PATH TO BE FOR HICO INSTEAD OF RESNET')
# state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/resnet50/best_ckpt.pth"
save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"
if HPC == "True":
    state_dict_path_dir = "/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth"
    save_dir="/l/users/alya.almsouti/checkpoints"
    dataset_root_dir="/l/users/alya.almsouti/Ultrasound/"
    print('inside')
CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "ultrasound-videos", 
    "model": "transformer",
    "use_separate_transformer": False,
    "backbone":"hico",
    "add_radon":0,

    # "resume" : "/home/alyaalmsouti/VideoWise/checkpoints/5_fold_transformer_hico_frozen_adamw_20251110_160848",
    # "resume_run_id":"1n4exk6s",
    # data
    # "dataset_name": "ClassLabel_Less_New",
    # "dataset_root": "/l/users/alya.almsouti/Ultrasound/ClassLabels_Less_New",
    "hierarchical" : True, 
    "splits_dir":f'{dataset_root_dir}removed_healthy_for_unhealthy/5_fold/4_Classes',
    "frames_root":f'{dataset_root_dir}Lung_Database_Frames',
    "n_splits" : 5,
    "img_size": 224,
    "num_classes":4,
    "max_len" : 50,
    "extreme_aug" : False,
    # training
    "device": "cuda:3" if torch.cuda.is_available() else "cpu",
    "epochs": 100,
    "batch_size": 8,
    "equal_batches": True,
    "target_per_epoch": 100,  
    "num_workers": 2,
    "learning_rate": 1e-5,
    "backbone_learning_rate": 5e-6,
    "weight_decay": 0.005,
    # "warmup_ratio": 0.1,     # 10% steps for warmup
    "freeze_backbone": 3, # 0 for dont freeze, 1 for freeze, 2 for Linear Probing, 3 linear probing then full finetuning, 4 linear probing and partial finetuning
    "probing_epochs":3,
    "average_and_concat" : False, 
    "seed": 42,
    "print_every": 50,
    "patience": 10,      
    "optimizer": "sgd",   # or "sgd"
    "momentum": 0.9,        # used by SGD
    "nesterov": True,   
    "label_smoothing":0.1,
    "embedding_dim": 256,
    "nhead": 1,
    "num_layers": 1,        
    "dim_feedforward": 512,
    "dropout": 0.25,
    "p_proj_dropout":0,
    "p_cat_dropout" : 0,
    "add_new_dropout_layer" :0,
    "state_dict_path": state_dict_path_dir,

    "save_dir": save_dir,
}
# get env


WANDB_KEYS = [
    "add_new_dropout_layer","add_radon","average_and_concat","backbone","backbone_learning_rate","batch_size","extreme_aug","device", "dim_feedforward","dropout",
    "embedding_dim","epochs","equal_batches","freeze_backbone","hierarchical","label_smoothing", "learning_rate","max_len","momentum","model",
    "nesterov","nhead","num_classes","num_layers","num_workers","optimizer","p_cat_dropout","p_proj_dropout","probing_epochs","splits_dir",
    "target_per_epoch","use_separate_transformer","weight_decay"
]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}
# =========================
# Utils
# =========================
def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

def plot_and_save_confusion_matrix(cm_norm, save_path, class_names=None, title="Normalized Confusion Matrix"):
    num_classes = len(class_names)
    plt.figure(figsize=(8, 8))
    im = plt.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=14)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    current_num_classes = len(cm_norm[0])
    # print('cm_norm', cm_norm)
    # Add text values
    thresh = cm_norm.max() / 2.0
    for i in range(current_num_classes):
        for j in range(current_num_classes):
            val = cm_norm[i, j]
            plt.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=12, fontweight="bold"
            )

    plt.xticks(np.arange(num_classes), class_names, rotation=45, ha="right", fontsize=11)
    plt.yticks(np.arange(num_classes), class_names, fontsize=11)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.close()

def save_checkpoint(state, is_best: bool, save_dir: str, fold_num:int, exp_name:str,val_metrics,train_metrics, num_classes, epoch):
    save_dir = os.path.join(save_dir,exp_name, f'fold_{fold_num}')
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    name = 'last'
    if epoch is not None:
        name = f'epoch_{epoch}'
    last_path = os.path.join(save_dir, f"{name}.pt")
    best_path = os.path.join(save_dir, "best.pt")
    torch.save(state, last_path)
    if is_best:
        torch.save(state, best_path)

        plot_and_save_confusion_matrix(
            val_metrics["confusion_matrix_norm"],
            save_path=os.path.join(save_dir, "val_confusion_matrix_norm.png"),
            class_names=[str(i) for i in range(num_classes)]
        )
        plot_and_save_confusion_matrix(
            train_metrics["confusion_matrix_norm"],
            save_path=os.path.join(save_dir, "train_confusion_matrix_norm.png"),
            class_names=[str(i) for i in range(num_classes)]
        )

        #  change to list instead of numpy 
        for key in ["confusion_matrix", "confusion_matrix_norm"]:
            if isinstance(val_metrics[key], np.ndarray):
                val_metrics[key] = val_metrics[key].tolist()
            if isinstance(train_metrics[key], np.ndarray):
                train_metrics[key] = train_metrics[key].tolist()

        best_val_metrics_path = os.path.join(save_dir,"best_val_metrics.json")
        with open(best_val_metrics_path, "w") as f:
            json.dump(val_metrics, f, indent=4)
    
        corr_train_metrics_path = os.path.join(save_dir,"corr_train_metrics.json")
        with open(corr_train_metrics_path, "w") as f:
            json.dump(train_metrics, f, indent=4)

    
    return last_path, (best_path if is_best else None)

def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def _metrics_from_preds(all_labels, all_preds):
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(CFG["num_classes"])))
    # normalize by row (true class)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return {
        "balanced_acc": balanced_accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "confusion_matrix": cm,         
        "confusion_matrix_norm": cm_norm
    }



# =========================
# Train / Val loops
# =========================
def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, cfg):
    model.train()
    total_loss = 0.0
    total_loss_binary = 0.0
    total_loss_subtype = 0.0
    total_samples = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        assert torch.isfinite(images).all(), "NaN/Inf in images"
        assert torch.isfinite(attn_mask).all(), "NaN/Inf in attn_mask"
        assert labels.dtype == torch.long
        assert 0 <= labels.min() and labels.max() < cfg["num_classes"]

        optimizer.zero_grad(set_to_none=True)

        if cfg['add_radon']:
            radon_values = batch[-1].to(device, non_blocking=True)
            out = model(images,radon_values, attn_mask)
        else:
            out = model(images, attn_mask)

        # if not torch.isfinite(out).all():
        #     print("Non-finite logits! Investigate attention/masking.")
        #     raise SystemExit
        
        if cfg['hierarchical']:
            logits_binary, logits_subtype = out  # (B, 2), (B, 3)
            # binary target: 0 = healthy, 1 = unhealthy
            is_unhealthy = (labels != 0).long()
            loss_binary = F.cross_entropy(logits_binary, is_unhealthy)

            # subtype loss only on unhealthy samples
            mask_unhealthy = is_unhealthy == 1
            if mask_unhealthy.any():
                subtype_labels = labels[mask_unhealthy] - 1  # 1,2,3 -> 0,1,2
                loss_subtype = F.cross_entropy(
                    logits_subtype[mask_unhealthy], subtype_labels
                )
            else:
                loss_subtype = torch.tensor(0.0, device=device)

            alpha = cfg.get("subtype_loss_weight", 1.0)
            loss = loss_binary + alpha * loss_subtype
            
            # build 4-class prediction for metrics
            with torch.no_grad():
                pred_binary = logits_binary.argmax(dim=1)   # 0 or 1
                pred_subtype = logits_subtype.argmax(dim=1) # 0,1,2
                preds = torch.where(
                    pred_binary == 0,
                    torch.zeros_like(pred_binary),  # healthy -> 0
                    pred_subtype + 1                # unhealthy -> 1,2,3
                )
        else:
            logits = out
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            loss_binary = torch.tensor(0.0, device=device)
            loss_subtype = torch.tensor(0.0, device=device)

        if not torch.isfinite(loss):
            print("Non-finite loss! Check class weights and logits distribution.")
            raise SystemExit
        
        # backwards
        loss.backward()
        # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

         # bookkeeping
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_binary += loss_binary.item() * bs
        total_loss_subtype += loss_subtype.item() * bs
        total_samples += bs
        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

        if step % cfg["print_every"] == 0:
            pbar.set_postfix({
                "loss": f"{total_loss/total_samples:.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
            })

    if scheduler is not None:
        scheduler.step()
    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN TRAIN] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN TRAIN] predictions: ',[all_preds[i] for i in indices])
    print('[IN TRAIN] labels: ',[all_labels[i] for i in indices])

    epoch_loss = total_loss / max(1, total_samples)
    epoch_loss_binary = total_loss_binary / max(1, total_samples)
    epoch_loss_subtype = total_loss_subtype / max(1, total_samples)
    m = _metrics_from_preds(all_labels, all_preds)
    return {
        "loss": epoch_loss,
        "loss_binary": epoch_loss_binary,
        "loss_subtype": epoch_loss_subtype,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm" : m["confusion_matrix_norm"]
    }

@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, cfg):
    model.eval()
    total_loss = 0.0
    total_loss_binary = 0.0
    total_loss_subtype = 0.0
    total_samples = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Val", leave=False)
    for batch in pbar:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        if cfg['add_radon']:
            radon_values = batch[-1].to(device, non_blocking=True)
            out = model(images,radon_values, attn_mask)
        else:
            out = model(images, attn_mask)
        if cfg['hierarchical']:
            logits_binary, logits_subtype = out
            is_unhealthy = (labels != 0).long()
            loss_binary = F.cross_entropy(logits_binary, is_unhealthy)
            # subtype loss only on unhealthy samples
            mask_unhealthy = is_unhealthy == 1
            if mask_unhealthy.any():
                subtype_labels = labels[mask_unhealthy] - 1  # 1,2,3 -> 0,1,2
                loss_subtype = F.cross_entropy(
                    logits_subtype[mask_unhealthy], subtype_labels
                )
            else:
                loss_subtype = torch.tensor(0.0, device=device)
            alpha = cfg.get("subtype_loss_weight", 1.0)
            loss = loss_binary + alpha * loss_subtype
            pred_binary = logits_binary.argmax(dim=1)   # 0 or 1
            pred_subtype = logits_subtype.argmax(dim=1) # 0,1,2
            preds = torch.where(
                pred_binary == 0,
                torch.zeros_like(pred_binary),  # healthy -> class 0
                pred_subtype + 1                # unhealthy -> classes 1,2,3
            )
        else:
            logits = out
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            loss_binary = torch.tensor(0.0, device=device)
            loss_subtype = torch.tensor(0.0, device=device)
        

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_loss_binary += loss_binary.item() * bs
        total_loss_subtype += loss_subtype.item() * bs
        total_samples += bs

        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = total_loss / max(1, total_samples)
    epoch_loss_binary = total_loss_binary / max(1, total_samples)
    epoch_loss_subtype = total_loss_subtype / max(1, total_samples)
    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN VAL] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN VAL] predictions: ', [all_preds[i] for i in indices])
    print('[IN VAL] labels: ', [all_labels[i] for i in indices])

    m = _metrics_from_preds(all_labels, all_preds)
    return {
        "loss": epoch_loss,
        "loss_binary": epoch_loss_binary,
        "loss_subtype": epoch_loss_subtype,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm" : m["confusion_matrix_norm"]
    }


def add_speckle_noise(tensor, mean=0.0, std=0.1):
    noise = torch.randn_like(tensor) * std
    return tensor + tensor * noise

def apply_tgc(image, n_lines=4, sigma_strength=0.05):
    """Simulate Time Gain Compensation"""
    h, w = image.shape[1], image.shape[2]
    y = torch.arange(0, h).float().unsqueeze(1).repeat(1, w)
    tgc_filter = torch.zeros_like(y)

    sigma = h / (n_lines - 1)
    for i in range(n_lines):
        darkness = abs(torch.randn(1).item() * sigma_strength)
        mu = i * sigma
        tgc_filter += torch.exp(-((y - mu) ** 2) / (2 * (sigma / 2) ** 2)) * darkness

    tgc_filter = tgc_filter.unsqueeze(0).expand_as(image)
    return image + tgc_filter

def save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, save_dir, exp_name, fold):
     # save the average metrics
    val_metrics_to_avg = list(best_val_metrics.values())
    val_metric_names = val_metrics_to_avg[0].keys()

    val_summary_stats = {}
    val_summary_stats['fold'] = fold
    for metric in val_metric_names:
        if metric in ["confusion_matrix", "confusion_matrix_norm"]:
            continue
        values = [m[metric] for m in val_metrics_to_avg]
        val_summary_stats[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }

    # Save summary to JSON
    val_summary_path = os.path.join(save_dir, exp_name, "final_metrics.json")
    with open(val_summary_path, "w") as f:
        json.dump(val_summary_stats, f, indent=4)

    train_metrics_to_avg = list(corresponding_train_metrics.values())
    train_metrics_names = train_metrics_to_avg[0].keys()
    train_summary_stats = {}
    train_summary_stats['fold'] = fold
    for metric in train_metrics_names:
        if metric in ["confusion_matrix", "confusion_matrix_norm"]:
            continue
        values = [m[metric] for m in train_metrics_to_avg]
        train_summary_stats[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }
    train_summary_path = os.path.join(save_dir, exp_name, "final_metrics_train.json")
    with open(train_summary_path, "w") as f:
        json.dump(train_summary_stats, f, indent=4)
# =========================
# Main
# =========================
def main():
    cfg = CFG
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{cfg['n_splits']}_fold_{cfg['model']}_{cfg['backbone']}_{'frozen' if cfg['freeze_backbone'] else 'unfrozen'}_{timestamp}"
    resume_path = cfg.get("resume")
    if resume_path:
        run_name = cfg["resume"].split('/')[-1]
    exp_name = run_name

    # exp_name = f"{run_name}_{timestamp}"

    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    print(f"Using device: {device}")


    # datasets / loaders
    if cfg["extreme_aug"]:
        train_transforms = T.Compose(
                [
                    T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                    T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
                    T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.3, 1.0))], p=0.8), 
                    T.RandomHorizontalFlip(0.5),
                    T.RandomApply([T.RandomRotation(degrees=75)], p=0.8),
                    T.RandomApply([T.ColorJitter(brightness=0.2, contrast=(0.9, 1.1))], p = 0.5),
                    T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.8),
                    T.ToTensor(),
                    T.Lambda(lambda x: add_speckle_noise(x) if random.random() < 0.8 else x),
                    T.Lambda(lambda x: apply_tgc(x) if random.random() < 0.5 else x),
                    T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD),),
                ]
        )
    else:
        train_transforms = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
                T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.3, 1.0))], p=0.8),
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
        ckpt = torch.load(ckpt_path, map_location=device)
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
        train_set_ids = csv_file[csv_file['split'] != fold]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == fold]['Patient_ID'].tolist()
    
        train_set = GroupedVideoDataset(cfg["frames_root"],train_set_ids,labels_df,cfg["max_len"],cfg['num_classes'],cfg['add_radon'], transform=train_transforms)
        val_set = GroupedVideoDataset(cfg["frames_root"],val_set_ids,labels_df,cfg["max_len"],cfg['num_classes'],cfg['add_radon'], transform=val_transforms)
        print('Train and Val set sizes', len(train_set), len(val_set))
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
        
        # model
        if cfg["model"] == 'transformer':
            model = HicoTransfromer(
                state_dict_path=cfg["state_dict_path"],
                embedding_dim=cfg["embedding_dim"],
                num_classes=cfg["num_classes"],
                nhead=cfg["nhead"],
                num_layers=cfg["num_layers"],
                dim_feedforward=cfg["dim_feedforward"],
                dropout=cfg["dropout"],
                freeze_image_encoder = cfg["freeze_backbone"],
                backbone=cfg['backbone'],
                add_new_dropout_layer=cfg["add_new_dropout_layer"],
                p_proj=cfg["p_proj_dropout"],
                p_cat=cfg["p_cat_dropout"],
                hierarchical=cfg['hierarchical']
            )
        elif cfg["model"] == 'transformer_with_radon':
            model = HicoTransfromerRadon(
                state_dict_path=cfg["state_dict_path"],
                embedding_dim=cfg["embedding_dim"],
                num_classes=cfg["num_classes"],
                nhead=cfg["nhead"],
                num_layers=cfg["num_layers"],
                dim_feedforward=cfg["dim_feedforward"],
                dropout=cfg["dropout"],
                freeze_image_encoder = cfg["freeze_backbone"],
                backbone=cfg['backbone'],
                add_new_dropout_layer=cfg["add_new_dropout_layer"],
                p_proj=cfg["p_proj_dropout"],
                p_cat=cfg["p_cat_dropout"],
                radon_type=cfg["add_radon"],
                use_separate_transformer=cfg["use_separate_transformer"],
                average_and_concat=cfg["average_and_concat"]
            )
        elif cfg["model"] == '1dcnn':
            model = Hico1DCNN(
                embedding_dim=cfg["embedding_dim"],
                num_classes=cfg["num_classes"],
                freeze_image_encoder=cfg["freeze_backbone"]
            )
    
        model.to(device)
        print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")

        # loss / optimizer
        if not cfg['equal_batches']:
            labels = train_set.labels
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
            criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing = cfg['label_smoothing'])
            print(f"Computed class weights: {class_weights}")
        else:
            criterion = nn.CrossEntropyLoss()

        val_criterion = nn.CrossEntropyLoss()
        #  optimzer and scheduler
        bb_params = list(model.image_encoder.parameters())
        rest_params = [p for n, p in model.named_parameters()
                       if not n.startswith("image_encoder")]
        
        if cfg["freeze_backbone"] == 0:
            backbone_lr_init = cfg["backbone_learning_rate"]
        else:
            # 1,2: frozen entire run; 3,4: probing first then unfreeze later
            backbone_lr_init = 0.0
    
        opt_name = cfg.get("optimizer", "adamw").lower()
        if opt_name == "sgd":
            optimizer = optim.SGD(
                [
                    {"params": bb_params,   "lr": backbone_lr_init, "weight_decay": cfg["weight_decay"]},
                    {"params": rest_params, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]},
                ],
                momentum=cfg.get("momentum", 0.9),
                nesterov=cfg.get("nesterov", True),
            )

        elif opt_name == "adamw":
            optimizer = optim.AdamW(
                [
                    {"params": bb_params,   "lr": backbone_lr_init, "weight_decay": cfg["weight_decay"]},
                    {"params": rest_params, "lr": cfg["learning_rate"], "weight_decay": cfg["weight_decay"]},
                ]
            )

        # per-step scheduler: warmup -> cosine
        # total_steps = cfg["epochs"] * max(1, len(train_loader))
        # warmup_steps = max(1, int(cfg["warmup_ratio"] * total_steps))
        # main_steps = max(1, total_steps - warmup_steps)
        # total_steps = cfg["epochs"] * max(1, len(train_loader))
        # warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cfg["epochs"],
            eta_min=cfg["learning_rate"] * 0.1,
)
        # scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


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
            resume_path = None


        for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
            print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[0]['lr']:.2e})")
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
                    "lr": optimizer.param_groups[0]["lr"],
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

            print("REMOVED SAVING 1, 5, 10, 30 epochs")
            epoch_pass = None
            if HPC == 'True' and epoch in [1, 5, 10, 30]:
                epoch_pass = epoch
            
            last_path, best_path = save_checkpoint(state, is_best, cfg["save_dir"],fold, exp_name,val_metrics,train_metrics,cfg["num_classes"], epoch_pass)

            # # optionally sync to wandb cloud
            # if best_path and cfg["use_wandb"]:
            #     wandb.save(best_path)

            if cfg['freeze_backbone'] in [3, 4] and epoch == cfg['probing_epochs']:
                model.enable_full_finetuning(partial_unfreeze = (cfg['freeze_backbone'] == 4))
                optimizer.param_groups[0]["lr"] = cfg["backbone_learning_rate"]
            
            # early stopping
            if epochs_no_improve >= cfg["patience"]:
                print(f"Early stopping triggered after {cfg['patience']} epochs without improvement.")
                break

        print(f"FOLD {fold} Training finished.")
        save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, cfg['save_dir'], exp_name, fold)

        if cfg["use_wandb"]:
            wandb.finish()

    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")


if __name__ == "__main__":
    main()
