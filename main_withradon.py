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
from video_datasets.dataset_with_radon import GroupedVideoDataset, collate_videos
from video_datasets.frame_dataset import FrameDataset
from models.model_vit_radon import BaselineRadon
import torch.nn.functional as F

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
    "project": "with_radon", 

    "backbone":"vit_small",
    "video_aggregator": "transformer",
    "radon_type":1,
    "join_after_transformer" : False,

    # "resume" : f"{save_dir}/radon_1_after_True_vit_small_transformer",
    # "resume_run_id":"lh33yvl2",
    # data

    "splits_dir":f'{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes',
    "frames_root":f'{dataset_root_dir}/Lung_Database_Frames',

    "n_splits" : 5,
    "img_size": 224,
    "num_classes":4,

    "max_len" : 150,
    "batch_size": 2,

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


WANDB_KEYS = ["backbone","video_aggregator"]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}


# =========================
# Train / Val loops
# =========================

def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, cfg):
    model.train()
    total_loss = 0.0
    total_samples = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Train", leave=False)

    for step, batch in enumerate(pbar, 1):
        images = batch[0].to(device, non_blocking=True)
        radon_vals = batch[-1].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        assert torch.isfinite(images).all(), "NaN/Inf in images"
        assert 0 <= labels.min() and labels.max() < cfg["num_classes"]

        optimizer.zero_grad(set_to_none=True)

        logits = model(images, attn_mask, radon_vals)

        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)

        if not torch.isfinite(loss):
            print("Non-finite loss! Check class weights and logits distribution.")
            raise SystemExit
        
        # backwards
        loss.backward()
        optimizer.step()

         # bookkeeping
        bs = labels.size(0)
        total_loss += loss.item() * bs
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
    m = _metrics_from_preds(all_labels, all_preds, cfg)

    return {
        "loss": epoch_loss,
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
    total_samples = 0

    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc="Val", leave=False)
    for batch in pbar:
        images = batch[0].to(device, non_blocking=True)
        radon_vals = batch[-1].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        logits = model(images, attn_mask,radon_vals)

        loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        all_preds.extend(preds.detach().cpu().tolist())
        all_labels.extend(labels.detach().cpu().tolist())

    epoch_loss = total_loss / max(1, total_samples)

    indices = random.sample(range(len(all_preds)), min(50, len(all_preds)))
    print('[IN VAL] unique predictions: ', np.unique(np.array(all_preds)))
    print('[IN VAL] predictions: ', [all_preds[i] for i in indices])
    print('[IN VAL] labels: ', [all_labels[i] for i in indices])

    m = _metrics_from_preds(all_labels, all_preds, cfg)
    return {
        "loss": epoch_loss,
        "balanced_acc": m["balanced_acc"],
        "f1_macro": m["f1_macro"],
        "f1_weighted": m["f1_weighted"],
        "confusion_matrix": m["confusion_matrix"],
        "confusion_matrix_norm" : m["confusion_matrix_norm"]
    }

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
    run_name = f"radon_{cfg['radon_type']}_after_{cfg['join_after_transformer']}_{cfg['backbone']}_{cfg['video_aggregator']}"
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
        train_set_ids = csv_file[csv_file['split'] != fold]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == fold]['Patient_ID'].tolist()
        print('val_set_ids', val_set_ids)
    

        train_set = GroupedVideoDataset(cfg["frames_root"],train_set_ids,labels_df,cfg["max_len"],cfg['num_classes'], transform=train_transforms, radon_type=cfg['radon_type'])
        val_set = GroupedVideoDataset(cfg["frames_root"],val_set_ids,labels_df,cfg["max_len"],cfg['num_classes'],transform=val_transforms,radon_type=cfg['radon_type'])


        print('Train and Val set sizes', len(train_set), len(val_set))
        train_loader, val_loader = getDataLoaders(train_set, val_set, cfg)
        # model
        model = BaselineRadon(num_classes=cfg['num_classes'], backbone=cfg['backbone'], video_aggregator=cfg['video_aggregator'], radon_type=cfg['radon_type'], join_after_transformer=cfg['join_after_transformer'])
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
            model.load_state_dict(ckpt["model_state"], strict=True)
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



@torch.no_grad()
def evaluate_radon_importance_across_folds(cfg, exp_name):
    device = torch.device(cfg["device"])

    print("\n========== RADON PERMUTATION IMPORTANCE ==========\n")

    delta_f1_all = []

    # Load splits info
    labels_csv_path = os.path.join(cfg["splits_dir"], 'data_patient_zone_with_labels.csv')
    csv_file_path = os.path.join(cfg["splits_dir"], 'splits.csv')

    csv_file = pd.read_csv(csv_file_path)
    labels_df = pd.read_csv(labels_csv_path)

    for fold in range(cfg["n_splits"]):
        print(f"\n--- Fold {fold} ---")
         # Load best checkpoint
        best_ckpt_path = os.path.join(
            cfg["save_dir"],
            exp_name,
            f"fold_{fold}",
            "best.pt"
        )

        if os.path.exists(best_ckpt_path):
            print("Path exists")
        else:
            print("Path does not exist moving on ")
            continue

        val_set_ids = csv_file[csv_file['split'] == fold]['Patient_ID'].tolist()

        val_transforms = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((cfg['img_size'], cfg['img_size']),
                         interpolation=str_to_pil_interp('bicubic')),
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
                            std=torch.tensor(IMAGENET_DEFAULT_STD)),
            ]
        )

        val_set = GroupedVideoDataset(
            cfg["frames_root"],
            val_set_ids,
            labels_df,
            cfg["max_len"],
            cfg['num_classes'],
            transform=val_transforms,
            radon_type=cfg['radon_type']
        )

        val_loader = DataLoader(
            val_set,
            batch_size=cfg["batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            collate_fn=collate_videos,
            pin_memory=True,
        )

        # Build model
        model = BaselineRadon(
            num_classes=cfg['num_classes'],
            backbone=cfg['backbone'],
            video_aggregator=cfg['video_aggregator'],
            radon_type=cfg['radon_type'],
            join_after_transformer=cfg['join_after_transformer']
        )
        model.to(device)

       
        ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()

        all_labels = []
        all_preds_normal = []
        all_preds_shuffled = []

        for batch in tqdm(val_loader, leave=False):
            images = batch[0].to(device)
            radon_vals = batch[-1].to(device)
            labels = batch[2].to(device)
            attn_mask = batch[3].to(device)

            B = labels.size(0)

            # NORMAL
            logits_normal = model(images, attn_mask, radon_vals)
            preds_normal = logits_normal.argmax(dim=1)

            # SHUFFLED
            # idx = torch.randperm(B)
            # radon_shuffled = radon_vals[idx]
            radon_zero = torch.zeros_like(radon_vals)
            logits_shuffled = model(images, attn_mask, radon_zero)
            preds_shuffled = logits_shuffled.argmax(dim=1)

            all_labels.extend(labels.cpu().tolist())
            all_preds_normal.extend(preds_normal.cpu().tolist())
            all_preds_shuffled.extend(preds_shuffled.cpu().tolist())

        m_normal = _metrics_from_preds(all_labels, all_preds_normal, cfg)
        m_shuffled = _metrics_from_preds(all_labels, all_preds_shuffled, cfg)

        delta_f1 = m_normal["f1_macro"] - m_shuffled["f1_macro"]
        delta_f1_all.append(delta_f1)

        print(f"Normal F1:   {m_normal['f1_macro']:.4f}")
        print(f"Zeroed radon F1: {m_shuffled['f1_macro']:.4f}")
        print(f"Δ F1:        {delta_f1:.4f}")

    print("\n========== FINAL RESULTS ==========")
    print(f"Mean ΔF1 across folds: {np.mean(delta_f1_all):.4f}")
    print(f"Std  ΔF1 across folds: {np.std(delta_f1_all):.4f}")
    results_dict = {
        "delta_f1_per_fold": delta_f1_all,
        "mean_delta_f1": float(np.mean(delta_f1_all)),
        "std_delta_f1": float(np.std(delta_f1_all)),
    }

    save_path = os.path.join(cfg["save_dir"], exp_name, "radon_importance_results.json")

    with open(save_path, "w") as f:
        json.dump(results_dict, f, indent=4)

    print(f"\nSaved results to: {save_path}")

if __name__ == "__main__":
    cfg = CFG
    run_name = f"radon_{cfg['radon_type']}_after_{cfg['join_after_transformer']}_{cfg['backbone']}_{cfg['video_aggregator']}"
    evaluate_radon_importance_across_folds(cfg, run_name)

# if __name__ == "__main__":
#     main()
