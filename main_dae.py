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
from video_datasets.mask_dataset import GroupedVideoDataset
from models.vit_autoencoder import VisionTransformerAutoencoder 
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
HPC = os.getenv("HPC")
state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"

if HPC == "True":
    state_dict_path_dir = "/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth"
    save_dir="/l/users/alya.almsouti/checkpoints"
    dataset_root_dir="/l/users/alya.almsouti/Ultrasound/"

def ensure_rgb(img):
    return img.convert("RGB") if img.mode != "RGB" else img


# def add_gaussian_noise(x, sigma=0.1):
#     return x + torch.randn_like(x) * sigma



CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "dae-pretraining", 

    # "resume" : "/home/alyaalmsouti/VideoWise/checkpoints/ynet_20251224_133255",
    # "resume_run_id":"9d9kav14",
    # data
    "videos_used":"all_masks", # everything, all_masks :only frames with masks, all_annotated_masks: only frames with annotated masks
    "mask_paths_csv":f'/home/alyaalmsouti/lungus_dataset/masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv',
    'splits_dir': f'{dataset_root_dir}/removed_healthy_for_unhealthy/5_fold/4_Classes/splits.csv',
    "frames_root":f'{dataset_root_dir}Lung_Database_Frames',
    "img_size": 224,
    "num_workers":2,
    "batch_size": 64,

    # training
    "use_masks_loss": None,
    "device": "cuda:2" if torch.cuda.is_available() else "cpu",
    "epochs": 200,
    "learning_rate": 1e-4,
    "weight_decay": 0.05,
    "optimizer": "adamw",   # or "sgd" 

    "seed": 42,
    "patience": 50,      
    "save_dir": save_dir,
}

# print("CHANGE EPOCHS")
WANDB_KEYS = [
    "batch_size","device","epochs", "learning_rate","optimizer","weight_decay","videos_used"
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


def add_gaussian_noise_in_pixel_space(x_norm, sigma=0.1):
    """
    x_norm: [B,3,H,W] normalized with IMAGENET_DEFAULT_MEAN/STD
    returns: normalized noisy tensor
    """
    # 1) denorm -> pixel space [0,1]
    x_pix = _denorm_img(x_norm, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)

    # 2) add noise in pixel space, clamp
    x_pix_noisy = (x_pix + torch.randn_like(x_pix) * sigma).clamp(0, 1)

    # 3) renorm back
    mean = torch.as_tensor(IMAGENET_DEFAULT_MEAN, device=x_norm.device).view(1,3,1,1)
    std  = torch.as_tensor(IMAGENET_DEFAULT_STD,  device=x_norm.device).view(1,3,1,1)
    return (x_pix_noisy - mean) / std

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
# =========================
# Train / Val loops
# =========================
def train_one_epoch(model, loader, optimizer, scheduler, device, cfg, epoch: int, recon_vis_dir: str = None):
    model.train()
    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)  # [B,3,H,W]
        images_noisy = add_gaussian_noise_in_pixel_space(images, sigma=0.1)
        # masks = batch[1].to(device, non_blocking=True) # unused for AE pretraining

        optimizer.zero_grad(set_to_none=True)

        reconstruction_loss, pred = model(images, images_noisy)   # your model already returns (loss, pred)
        loss = reconstruction_loss

        loss.backward()
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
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

    return {"loss": total_loss / total_samples}


@torch.no_grad()
def validate_one_epoch(model, loader, device, cfg, epoch: int, recon_vis_dir: str = None):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        images_noisy = add_gaussian_noise_in_pixel_space(images, sigma=0.1)
        # masks = batch[1].to(device, non_blocking=True) # unused for AE pretraining

        reconstruction_loss, pred = model(images, images_noisy)   # your model already returns (loss, pred)
        loss = reconstruction_loss

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        # optional: save a couple recon visuals during val too
        if recon_vis_dir is not None:
            maybe_save_recon_images(images_noisy, model, pred, recon_vis_dir, epoch=epoch, step=step, p=0.01, train=False)

    return {"loss": total_loss / total_samples}



# =========================
# Train one epoch
# =========================
# best_val_metrics, corresponding_train_metrics = {}, {}

def train_one_fold(train_set_ids, val_set_ids, mask_paths_df, train_transforms, val_transforms, run_name, exp_name, cfg, device, fold):

    train_set = GroupedVideoDataset(train_set_ids,mask_paths_df, transform=train_transforms)
    val_set = GroupedVideoDataset(val_set_ids,mask_paths_df, transform=val_transforms)
    print("In FOLD ", fold)
    print('Train and Val set sizes', len(train_set), len(val_set))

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
    

    model = VisionTransformerAutoencoder(img_size=cfg['img_size'])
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
    best_val = float("inf")  # for AE: lower val loss is better
    history = {"train_loss": [], "val_loss": []}
    epochs_no_improve = 0
    recon_vis_dir = os.path.join(cfg["save_dir"], exp_name, f"fold_{fold}", "recon_vis")
    best_val_metrics = {}
    corresponding_train_metrics = {}


    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[0]['lr']:.2e})")
        start = time.time()

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, scheduler, device, cfg,
            epoch=epoch, recon_vis_dir=recon_vis_dir
        )
        val_metrics = validate_one_epoch(
            model, val_loader, device, cfg,
            epoch=epoch, recon_vis_dir=recon_vis_dir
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
                "train/loss": train_metrics["loss"],
                "val/loss": val_metrics["loss"],
                "lr": optimizer.param_groups[0]["lr"],
            })

        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "cfg": cfg,
            "history": history,
            "epochs_no_improve": epochs_no_improve,
        }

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
def gpu_is_free(gpu_id: int, util_thresh: int = 10, mem_used_thresh_mb: int = 8000) -> bool:
    """
    Returns True if GPU looks idle enough.
    util_thresh: max allowed GPU utilization (%)
    mem_used_thresh_mb: max allowed used memory (MB)
    """
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        util_str, mem_str = [x.strip() for x in out.split(",")]
        util = int(util_str)
        mem_used = int(mem_str)
        return (util <= util_thresh) and (mem_used <= mem_used_thresh_mb)
    except Exception:
        # If nvidia-smi is unavailable or parsing fails, don't block training.
        return True


def build_transforms(cfg):
    train_transforms = T.Compose([
        T.Lambda(ensure_rgb),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.RandomApply([T.RandomResizedCrop(cfg["img_size"], scale=(0.75, 1.0))], p=0.8),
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

    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point",
        cfg["frames_root"],
        regex=False,
    )
    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(r"/z(\d+)/", r"/Z\1/", regex=True)
    mask_paths_df["patient"] = mask_paths_df["patient_zone_id"].astype(str).str.split("_").str[0]
    patients = mask_paths_df["patient"].unique()

    splits_csv = pd.read_csv(cfg["splits_dir"])
    all_val_set_ids = splits_csv[splits_csv["split"] == fold]["Patient_ID"].tolist()
    val_set_ids = [p for p in all_val_set_ids if p in patients]
    train_set_ids = [p for p in patients if p not in val_set_ids]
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
    run_name = f"dae_{timestamp}"
    exp_name = run_name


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
    mask_paths_df["patient"] = mask_paths_df["patient_zone_id"].astype(str).str.split("_").str[0]


    patients = mask_paths_df["patient"].unique()

    # Saving config
    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print(f"Config saved to {config_path}")

    splits_csv = pd.read_csv(cfg['splits_dir'])
    folds = len(splits_csv['split'].unique())

    for fold in range(folds):
    
        # train_set_ids = mask_paths_df.iloc[train_idx]["patient"].unique().tolist()
        # val_set_ids   = mask_paths_df.iloc[val_idx]["patient"].unique().tolist()

        all_val_set_ids = splits_csv[splits_csv['split']==fold]['Patient_ID'].tolist()
        val_set_ids = [patient for patient in all_val_set_ids if patient in patients]

        train_set_ids = [patient for patient in patients if patient not in val_set_ids]
        # print("RMOVE HERE ALSO")
        # val_set_ids = val_set_ids[:2]
        # train_set_ids = train_set_ids[:2]
        train_one_fold(train_set_ids, val_set_ids, mask_paths_df, train_transforms, val_transforms, run_name, exp_name,cfg, device, fold)


def main_parallel():
    cfg = CFG

    # one shared experiment name for all folds
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"dae_{timestamp}"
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
    for fold in range(folds):
        fold_queue.put(fold)

    # spawn 1 worker per GPU
    gpu_ids = [0, 1, 2, 3]  # adjust if needed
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
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main_parallel()