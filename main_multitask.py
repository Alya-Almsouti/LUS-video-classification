import os
import re
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms.v2 as T
import wandb

from dotenv import load_dotenv
from sklearn.utils.class_weight import compute_class_weight
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from video_datasets.dataset import GroupedVideoDataset
from models.multitask_model import YNetVideoModel

from utils.core import set_seed, count_trainable_params,count_frozen_params, save_checkpoint, save_stats_on_val_train_metrics
from utils.train import train_one_epoch, validate_one_epoch, build_loaders, configure_mask_df, build_optimizer, build_scheduler

from models.autoencoder_downstream import DAE_Downstream 

import argparse

# =========================
# Config
# =========================
# torch.autograd.set_detect_anomaly(True)

load_dotenv()
MACHINE = os.getenv("MACHINE")
base_checkpoints_path = '/data/alyaalmsouti/'
save_dir="/data/alyaalmsouti/checkpoints"
dataset_root_dir="/data/alyaalmsouti/lungus_dataset/"

if MACHINE == "HPC":
    save_dir="/l/users/alya.almsouti/checkpoints"
    dataset_root_dir="/l/users/alya.almsouti/lungus_dataset/"
    base_checkpoints_path = '/l/users/alya.almsouti/'

elif MACHINE == "machine108":
    save_dir="/home/alyaalmsouti/VideoWise/checkpoints"
    dataset_root_dir="/home/alyaalmsouti/lungus_dataset/"
    base_checkpoints_path =''

CFG: Dict[str, Any] = {
    "use_wandb": True,
    "project": "dae_downstream", #multitask
    "patch_aggregation" : "cls",
    
    "seg_loss_weight": 0,
    "pretrained_model_path":f"{base_checkpoints_path}checkpoints/dae_hmbd51_pretrained_base20260220_125657",
    "other_classes":True,
    # "splits_dir": f"{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes",
    "splits_dir": f"/home/alya.almsouti/.cache/kagglehub",
    # "splits_dir": f"{dataset_root_dir}consolidations_vs_not",
    # "frames_root": f"{dataset_root_dir}Lung_Database_Frames",
    "frames_root": f"",
    # "mask_paths_csv_path": f"{dataset_root_dir}masks_stuff/all_masks_with_clean_marked.csv",
    "mask_paths_csv_path": f"/home/alya.almsouti/.cache/kagglehub/mask_folder_paths.csv",

    "n_splits": 5,
    "img_size": 224,
    "num_classes": 4,
    "max_len": 150,
    "batch_size": 2,

    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "epochs": 100,
    "num_workers": 2,
    "equal_batches": False,
    "target_per_epoch": 100,
    "learning_rate": 1e-5,
    "backbone_learning_rate": 5e-6,
    "weight_decay": 0.01,

    "probing_epochs": 3,
    "freeze_backbone":1, 

    "seed": 42,
    "patience": 20,
    "optimizer": "adamw",
    "label_smoothing": 0.1,
    "momentum": 0.9,
    "nesterov": True,

    "embedding_dim": 512,
    "nhead": 4,
    "num_layers": 2,
    "dim_feedforward": 1024,
    "dropout": 0.3,

    "save_dir": save_dir,
}
if CFG['project']=='dae_downstream':
    WANDB_KEYS = [
        "backbone_learning_rate", "batch_size", "device",
        "dim_feedforward", "dropout", "embedding_dim", "epochs", "equal_batches",
        "freeze_backbone", "label_smoothing", "learning_rate", "max_len", "momentum",
        "nesterov", "nhead", "num_classes", "num_layers", "num_workers",
        "optimizer", "probing_epochs", "seg_loss_weight", "splits_dir",
        "target_per_epoch", "video_aggregator", "weight_decay", "with_decoder_branch",
    ]
else:
    WANDB_KEYS = [
        "average_and_concat", "backbone", "backbone_learning_rate", "batch_size", "device",
        "dim_feedforward", "dropout", "embedding_dim", "epochs", "equal_batches",
        "freeze_backbone", "label_smoothing", "learning_rate", "max_len", "momentum",
        "nesterov", "nhead", "num_classes", "num_layers", "num_workers",
        "optimizer", "probing_epochs", "seg_loss_weight", "splits_dir",
        "target_per_epoch", "video_aggregator", "weight_decay", "with_decoder_branch",
    ]
wandb_cfg = {k: CFG[k] for k in WANDB_KEYS if k in CFG}

wandb_cfg['pretrained_path'] = CFG['pretrained_model_path'].split('/')[-1]


model_cfg = {
    "encoder": {
            "patch_size": 16,
            "embed_dim": 768,
            "depth": 12,
            "num_heads": 12,
            "mlp_ratio": 4.0
        },
    "decoder": {
            "embed_dim": 512,
            "depth": 8,
            "num_heads": 6
    }}
config_path = f"{CFG['pretrained_model_path']}/config.json"
if os.path.exists(config_path):
    with open(config_path, "r") as f:
        cfg = json.load(f)
        model_cfg = cfg['model_cfg']
        model_cfg['use_imagenet_pretrained_weights'] = cfg['use_imagenet_pretrained_weights']


# =========================
# Fold training
# =========================
def train_one_fold(fold, splits_df, mask_paths_df, train_transforms, val_transforms, labels_df, cfg, device, run_name, exp_name, resume_path, best_val_metrics, corresponding_train_metrics, ckpt=None,):
    
    # Dataset Loading
    train_ids = splits_df[splits_df["split"] != fold]["Patient_ID"].tolist()
    val_ids = splits_df[splits_df["split"] == fold]["Patient_ID"].tolist()

    masks = bool(cfg["seg_loss_weight"])
    train_set = GroupedVideoDataset(cfg["frames_root"], train_ids, labels_df, cfg["max_len"], cfg["num_classes"],transform=train_transforms, masks=masks, masks_df=mask_paths_df)
    val_set = GroupedVideoDataset(cfg["frames_root"], val_ids, labels_df, cfg["max_len"], cfg["num_classes"],transform=val_transforms, masks=masks, masks_df=mask_paths_df)

    print("Train and Val set sizes", len(train_set), len(val_set))

    train_loader, val_loader = build_loaders(train_set, val_set, cfg)

    pretrained_model_state_path = None
    if "pretrained_model_path" in cfg:
        print(cfg['pretrained_model_path'])
        pretrained_model_state_path = f"{cfg['pretrained_model_path']}/fold_{fold}/best.pt"

    # Model Loading
    if cfg['project']=='dae_downstream':
        model = DAE_Downstream(encoder_model_cfg=model_cfg,
                               embedding_dim=cfg["embedding_dim"],
                               num_classes=cfg["num_classes"],
                               img_size=cfg["img_size"],
                               freeze_backbone=cfg["freeze_backbone"],
                               state_dict_path=pretrained_model_state_path,
                               patch_agg=cfg["patch_aggregation"]).to(device)
    else:
        model = YNetVideoModel(
            feat_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            encoder_name=cfg["backbone"],
            nhead=cfg["nhead"],
            num_transformer_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            average_and_concat=cfg["average_and_concat"],
            state_dict_path=pretrained_model_state_path,
            with_decoder_branch=cfg["with_decoder_branch"],
            video_aggregator=cfg["video_aggregator"],
            use_masks=masks
        ).to(device)

    print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")
    print(f"Frozen params: {count_frozen_params(model)/1e6:.2f}M")
    # loss
    if not cfg["equal_batches"]:
        labels = train_set.labels
        present_classes = np.unique(labels)
        cw_present = compute_class_weight("balanced", classes=present_classes, y=np.array(labels))
        full_weights = np.zeros(cfg["num_classes"], dtype=np.float32)
        full_weights[present_classes] = cw_present.astype(np.float32)
        weight_tensor = torch.tensor(full_weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=cfg["label_smoothing"])
        print("Computed class weights:", full_weights.tolist())
    else:
        criterion = nn.CrossEntropyLoss()

    val_criterion = nn.CrossEntropyLoss()

    # optimizer & scheduler
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    # wandb
    if cfg["use_wandb"]:
        if resume_path:
            wandb.init(project=cfg["project"], entity="alya-almsouti-mbzuai", id=cfg["resume_run_id"], resume="must")
        else:
            wandb_cfg["fold"] = fold
            wandb.init(project=cfg["project"], entity="alya-almsouti-mbzuai", name=run_name, config=wandb_cfg)
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")

    start_epoch = 0
    best_f1 = float("-inf")
    history = {"train_loss": [], "train_f1": [], "val_loss": [], "val_f1": []}
    epochs_no_improve = 0

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt.get("epoch", 0)
        history = ckpt.get("history", history)
        best_f1 = max(best_f1, max(history.get("val_f1", [-float("inf")])))
        resume_path = None

    for epoch in range(start_epoch + 1, cfg["epochs"] + 1):
        print(f"\nEpoch {epoch}/{cfg['epochs']} (lr={optimizer.param_groups[0]['lr']:.2e})")
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device, cfg)
        val_metrics = validate_one_epoch(model, val_loader, val_criterion, device, cfg)

        history["train_loss"].append(train_metrics["loss"])
        history["train_f1"].append(train_metrics["f1_macro"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_f1"].append(val_metrics["f1_macro"])

        elapsed = (time.time() - t0) / 60
        print(
            f"Epoch {epoch} | {elapsed:.1f}m | "
            f"train: loss {train_metrics['loss']:.4f}, f1 {train_metrics['f1_macro']:.4f} | "
            f"val: loss {val_metrics['loss']:.4f}, f1 {val_metrics['f1_macro']:.4f}"
        )

        if cfg["use_wandb"]:
            wandb.log({
                "epoch": epoch,
                **{f"train/{k}": v for k, v in train_metrics.items() if k not in ["confusion_matrix", "confusion_matrix_norm"]},
                **{f"val/{k}": v for k, v in val_metrics.items() if k not in ["confusion_matrix", "confusion_matrix_norm"]},
                "backbone_lr": optimizer.param_groups[0]["lr"],
                "lr": optimizer.param_groups[1]["lr"],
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

        val_f1 = val_metrics["f1_macro"]
        is_best = val_f1 > best_f1
        if is_best:
            best_f1 = val_f1
            epochs_no_improve = 0
            val_metrics['epoch'] = epoch
            train_metrics['epoch'] = epoch
            best_val_metrics[f"fold_{fold}"] = val_metrics
            corresponding_train_metrics[f"fold_{fold}"] = train_metrics
            print("✓ New best model!")
        else:
            epochs_no_improve += 1

        epoch_pass = None
        save_checkpoint(
            state, is_best, cfg["save_dir"], fold, exp_name,
            val_metrics, train_metrics, cfg["num_classes"], epoch_pass
        )

        if cfg['freeze_backbone'] != 1 and epoch == cfg["probing_epochs"]:
            model.enable_full_finetuning()
            optimizer.param_groups[0]["lr"] = cfg["backbone_learning_rate"]

             # RESET scheduler so backbone gets a full cosine
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg["epochs"] - epoch,
                eta_min=cfg["learning_rate"] * 0.1,
            )
            print('enabled partial/full finetuning')
            print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")
            print(f"Frozen params: {count_frozen_params(model)/1e6:.2f}M")

        if epochs_no_improve >= cfg["patience"]:
            print(f"Early stopping triggered after {cfg['patience']} epochs without improvement.")
            break

    print(f"FOLD {fold} Training finished.")
    save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, cfg["save_dir"], exp_name, fold)

    if cfg["use_wandb"]:
        wandb.finish()


# =========================
# Main
# =========================
def main():
    # for paralelizing the folds
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=None, help="Fold index to run (0..n_splits-1). If None, run all.")
    parser.add_argument("--gpu", type=int, default=None, help="GPU index to use. If None, use CUDA_VISIBLE_DEVICES.")
    args = parser.parse_args()

    cfg = CFG.copy()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"daedownstream_hmbd51_otherclasses_linear_prob_{cfg['freeze_backbone']}_{timestamp}"
    resume_path = cfg.get("resume")
    if resume_path:
        run_name = cfg["resume"].split("/")[-1]
    exp_name = run_name

    set_seed(cfg["seed"])

    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device(cfg["device"])
    print("Using device:", device)

    train_transforms = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.RandomApply([T.RandomResizedCrop(cfg["img_size"], scale=(0.7, 1.0))], p=0.8),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.RandomRotation(degrees=10)], p=0.8),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    val_transforms = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((cfg["img_size"], cfg["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])


    mask_paths_df = configure_mask_df(cfg)
    # splits_df = pd.read_csv(f"{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes/splits.csv")
    if cfg['other_classes']:
        splits_df = pd.read_csv(os.path.join(cfg["splits_dir"], "splits_42.csv"))
    else:
        splits_df = pd.read_csv(os.path.join(cfg["splits_dir"], "splits_4.csv"))
    labels_df = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))

    # If im resuming block
    start_fold = 0
    ckpt = None
    if resume_path and os.path.isdir(resume_path):
        fold_dirs = [d for d in os.listdir(resume_path) if re.match(r"^fold_\d+$", d)]
        fold_nums = [int(d.split("_")[1]) for d in fold_dirs]
        start_fold = max(fold_nums) if fold_nums else 0
        ckpt_path = os.path.join(resume_path, f"fold_{start_fold}", "last.pt")
        ckpt = torch.load(ckpt_path, map_location=device)
        cfg_old = ckpt.get("cfg", cfg)
        cfg = {**cfg_old, "resume_run_id": cfg["resume_run_id"]}
        print(f"Resuming from: {resume_path} fold: {start_fold} run: {run_name} resume_run_id: {cfg['resume_run_id']}")

    # save config file
    config_path = os.path.join(cfg["save_dir"], exp_name, "config.json")
    Path(os.path.dirname(config_path)).mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(cfg, f, indent=4)
    print("Config saved to", config_path)

    best_val_metrics, corresponding_train_metrics = {}, {}


    if args.fold is not None:
        fold_list = [args.fold]
    else:
        fold_list = list(range(cfg["n_splits"]))
    # print("ONLY FIRST FOLD")
    # fold_list = [0]
    # If i want to resume its different idk
    for fold in fold_list:
        train_one_fold(
            fold, splits_df, mask_paths_df,
            train_transforms, val_transforms, labels_df,
            cfg, device, run_name, exp_name,
            resume_path,
            best_val_metrics, corresponding_train_metrics,
            ckpt=ckpt if fold == start_fold else None,
        )


if __name__ == "__main__":
    main()
