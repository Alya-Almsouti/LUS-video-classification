import os
import time
from pathlib import Path
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb
import pandas as pd
import torchvision.transforms.v2 as T
from datetime import datetime
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
import json
# --- your modules ---
from utils.core import *
from video_datasets.mask_dataset import FrameMaskDataset, collate_fn
import segmentation_models_pytorch as smp
import random
# for sam3
from transformers import Sam3TrackerProcessor, Sam3TrackerModel
from accelerate import Accelerator
import torch
from PIL import Image
import requests
from peft import LoraConfig, get_peft_model

# =========================
# Config
# =========================
torch.autograd.set_detect_anomaly(True)

from dotenv import load_dotenv
load_dotenv()
HPC = os.getenv("HPC")

state_dict_path_dir = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"

if HPC == "True":
    state_dict_path_dir = "/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth"
    save_dir="/l/users/alya.almsouti/checkpoints"
    dataset_root_dir="/l/users/alya.almsouti/lungus_dataset/"
    print('inside')

CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "segmentation", 
    "backbone":"resnet18",
    "videos_used":"only_annotated", # only_annotated, all_masks
    "model":"sam3", 

    # "resume" : "/home/alyaalmsouti/VideoWise/checkpoints/ynet_20251224_133255",
    # "resume_run_id":"9d9kav14",
    # data
    "mask_paths_csv":f'{dataset_root_dir}masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv',
    'splits_dir': f'{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes/splits.csv',
    "frames_root":f'{dataset_root_dir}Lung_Database_Frames',
    # "n_splits" : 5,
    "img_size": 224,
    # training
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "epochs": 3,
    "batch_size": 2,
    "num_workers":2,
    "learning_rate": 1e-4,
    "backbone_learning_rate": 1e-5,
    "weight_decay": 0.005,
    "freeze_backbone": 0, # 0 for dont freeze, 1 for freeze
    "seed": 42,
    "print_every": 50,
    "patience": 10,      
    "optimizer": "adamw",   # or "sgd"
    "momentum": 0.9,        # used by SGD
    "nesterov": True,   
    "label_smoothing":0.1,
    "embedding_dim": 256,
    "state_dict_path": state_dict_path_dir,
    "save_dir": save_dir,
}


WANDB_KEYS = [
    "backbone","backbone_learning_rate","batch_size","device",
    "epochs","freeze_backbone","label_smoothing", "learning_rate","momentum",
    "nesterov","num_workers","optimizer","weight_decay","videos_used"
]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}


bce_loss = nn.BCEWithLogitsLoss()
dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

def segmentation_loss_fn(logits, masks):
    # logits: [B,1,H,W]
    # masks:  [B,1,H,W] float {0,1}
    return 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

def dice_score(preds, targets, eps=1e-7):
    # preds, targets: [B,1,H,W] binary {0,1}
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)

    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)

    dice = (2 * intersection + eps) / (union + eps)
    return dice.mean()

# =========================
# Train / Val loops
# =========================
def train_one_epoch(model,processor, loader, loss_fn, optimizer, scheduler, device, cfg, epoch):
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Train", leave=False)
    for step, batch in enumerate(pbar, 1):
        # prep inputs
        images = batch[0]
        masks  = batch[1].to(device, non_blocking=True)
        input_points, input_labels = batch[3]
        pt_z_num_ids = batch[4]
        valid = (input_labels != -1)       
        input_points = [[p[v].tolist()] for p, v in zip(input_points, valid)] 
        input_labels = [[l[v].tolist()] for l, v in zip(input_labels, valid)]
        try:
            inputs = processor(images=images, input_points=input_points, input_labels=input_labels, return_tensors="pt").to(device)
        except Exception as e:
            print('error in ', pt_z_num_ids)
        optimizer.zero_grad(set_to_none=True)
        # forward through the model
        outputs = model(**inputs, multimask_output=False)
        # logits
        pred_logits = outputs.pred_masks[:, 0, 0]          # -> [B, H, W]
        pred_logits = pred_logits.unsqueeze(1) 
        # mask
        all_masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])
        pred_bin = torch.stack([m[0] for m in all_masks], dim=0).unsqueeze(1).float()  # [B,1,H,W]

        # calc loss
        gt_masks = F.interpolate(masks.float(), size=pred_logits.shape[-2:], mode="nearest")
        loss = loss_fn(pred_logits, gt_masks)
        
        if random.random() < 0.02:  # ~2% of batches
            os.makedirs("vis", exist_ok=True)

            # pred mask at image resolution
            pred_bin_vis = (torch.sigmoid(pred_logits) > 0.5).float()
            pred_vis = F.interpolate(pred_bin_vis, size=images.shape[-2:], mode="nearest")

            # take first sample in batch
            img = images[0].detach().cpu()
            mask = pred_vis[0, 0].detach().cpu()

            # denormalize ImageNet
            mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(3,1,1)
            std  = torch.tensor(IMAGENET_DEFAULT_STD).view(3,1,1)
            img = (img * std + mean).clamp(0,1)

            # overlay (red)
            img = img.permute(1,2,0).numpy()
            mask = mask.numpy() > 0.5
            img[mask] = img[mask] * 0.6 + np.array([1.0, 0.0, 0.0]) * 0.4

            from PIL import Image
            Image.fromarray((img * 255).astype("uint8")).save(
                f"vis/train_e{epoch:03d}_s{step:06d}.png"
            )

        loss.backward()
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        # calc dice
        gt = masks.detach().float().cpu()
        batch_dice = dice_score(pred_bin, gt).item()

        total_dice += batch_dice * bs
        if step % cfg["print_every"] == 0:
            pbar.set_postfix(
                loss=f"{total_loss/total_samples:.4f}",
                dice=f"{total_dice/total_samples:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )
        # print('REMOVe')
        # break

    if scheduler is not None:
        scheduler.step()

    return {
        "loss": total_loss / total_samples,
        "dice": total_dice / total_samples,
    }

@torch.no_grad()
def validate_one_epoch(model,processor, loader, loss_fn, device, cfg):
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Val", leave=False)
    for batch in pbar:
        # prep inputs
        images = batch[0]
        masks  = batch[1].to(device, non_blocking=True)
        input_points, input_labels = batch[3]
        valid = (input_labels != -1)       
        input_points = [[p[v].tolist()] for p, v in zip(input_points, valid)] 
        input_labels = [[l[v].tolist()] for l, v in zip(input_labels, valid)]
        inputs = processor(images=images, input_points=input_points, input_labels=input_labels, return_tensors="pt").to(device)

        # forward through the model
        outputs = model(**inputs, multimask_output=False)
        # logits
        pred_logits = outputs.pred_masks[:, 0, 0]          # -> [B, H, W]
        pred_logits = pred_logits.unsqueeze(1) 
        # mask
        all_masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])
        pred_bin = torch.stack([m[0] for m in all_masks], dim=0).unsqueeze(1).float()  # [B,1,H,W]

        # calc loss
        gt_masks = F.interpolate(masks.float(), size=pred_logits.shape[-2:], mode="nearest")
        loss = loss_fn(pred_logits, gt_masks)

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        # calc dice
        gt = masks.detach().float().cpu()
        batch_dice = dice_score(pred_bin, gt).item()

        total_dice += batch_dice * bs
        # print('REMOVe')
        # break

    return {
        "loss": total_loss / total_samples,
        "dice": total_dice / total_samples,
    }


# =========================
# Train one fold
# =========================
best_val_metrics, corresponding_train_metrics = {}, {}
def train_one_fold(train_set_ids, val_set_ids, mask_paths_df, train_transforms, val_transforms, run_name, exp_name, cfg, device,resume_path, fold):

    
    train_set = FrameMaskDataset(train_set_ids,mask_paths_df, transform=train_transforms,get_points=True)
    val_set = FrameMaskDataset(val_set_ids,mask_paths_df, transform=val_transforms, get_points=True)
    print("In FOLD ", fold)
    print('Train and Val set sizes', len(train_set), len(val_set))

    train_loader = DataLoader(
            train_set,
            batch_size=cfg["batch_size"],
            shuffle=True,
            num_workers=cfg["num_workers"],
            pin_memory=True,
            drop_last=False,
            collate_fn = collate_fn 
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=False,
        collate_fn = collate_fn 
    )
    
    
    model = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device)
    peft_config = LoraConfig(
        r=4,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"]  # optionally indicate target modules
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")
    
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
        eta_min=cfg["learning_rate"] * 0.75,)
    # --- wandb init ---
    if cfg["use_wandb"]:
        if resume_path:
            wandb.init(project=cfg["project"],entity="alya-almsouti-mbzuai",id=cfg["resume_run_id"],resume="must")
        else:
            wandb.init(project=cfg["project"], entity = "alya-almsouti-mbzuai", name=run_name, config=wandb_cfg)
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
    
    # training
    start_epoch = 0
    best_f1 = float("-inf")
    history = {"train_loss": [], "train_dice": [], "val_loss": [], "val_dice": []}
    epochs_no_improve = 0

    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[0]['lr']:.2e})")
        start = time.time()

        train_metrics = train_one_epoch(model,processor, train_loader, segmentation_loss_fn, optimizer, scheduler, device, cfg, epoch)
        val_metrics = validate_one_epoch(model, processor,val_loader, segmentation_loss_fn, device, cfg)


        history["train_loss"].append(train_metrics['loss'])
        history["train_dice"].append(train_metrics['dice'])
        history["val_loss"].append(val_metrics['loss'])
        history["val_dice"].append(val_metrics['dice'])
        elapsed = time.time() - start
        print(f"Epoch {epoch} | {elapsed/60:.1f}m | "
            f"train: loss {train_metrics['loss']:.4f}, dice {train_metrics['dice']} | "
            f"val: loss {val_metrics['loss']:.4f}, dice {val_metrics['dice']:.4f}")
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
        val_f1 = val_metrics['dice']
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

        fold_dir = os.path.join(cfg["save_dir"], exp_name, f"fold_{fold}")
        Path(fold_dir).mkdir(parents=True, exist_ok=True)

        # save current epoch metrics:
        val_metrics_path = os.path.join(fold_dir, 'val.json')
        train_metrics_path = os.path.join(fold_dir, 'train.json')

        with open(val_metrics_path, "w") as f:
            json.dump(best_val_metrics, f, indent=4)
        with open(train_metrics_path, "w") as f:
            json.dump(corresponding_train_metrics, f, indent=4)

        if is_best:
            best_path = os.path.join(fold_dir, "best_adapter")
            model.save_pretrained(best_path)
            
        last_path = os.path.join(fold_dir, "last_adapter")
        model.save_pretrained(last_path)
        torch.save(
            {
                "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_f1": best_f1,
                "epochs_no_improve": epochs_no_improve,
            },
            os.path.join(last_path, "trainer_state.pt")
        )
        # early stopping
        if epochs_no_improve >= cfg["patience"]:
            print(f"Early stopping triggered after {cfg['patience']} epochs without improvement.")
            break

        save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, cfg['save_dir'], exp_name, fold)

    if cfg["use_wandb"]:
        wandb.finish()
# =========================
# Main
# =========================

def main():
    cfg = CFG
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"unet_sam3_{timestamp}"
    resume_path = cfg.get("resume")
    if resume_path:
        run_name = cfg["resume"].split('/')[-1]
    exp_name = run_name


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
    if cfg['videos_used'] == 'only_annotated':
        mask_paths_df = mask_paths_df[mask_paths_df['annotator']  != -1]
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
        val_set_ids = [idd for idd in all_val_set_ids if idd in patients]
        all_train_set_ids = splits_csv[splits_csv['split']!=fold]['Patient_ID'].tolist()
        train_set_ids = [idd for idd in all_train_set_ids if idd in patients]
        # print(len(val_set_ids), len(train_set_ids))
        train_one_fold(train_set_ids, val_set_ids, mask_paths_df, train_transforms, val_transforms, run_name, exp_name,cfg, device,resume_path, fold)


    


if __name__ == "__main__":
    main()
