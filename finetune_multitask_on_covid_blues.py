import os
import json
import random
import argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import torchvision.transforms.v2 as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
import wandb

from models.autoencoder_downstream import DAE_Downstream
from models.model_baseline import Baseline
from video_datasets.dataset import GroupedVideoDataset, collate_videos
from video_datasets.frame_dataset import FrameDataset

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def add_speckle_noise(x, std=0.05):
    noise = torch.randn_like(x) * std
    return torch.clamp(x + x * noise, 0.0, 1.0)


def build_loaders(train_ds, val_ds, batch_size=2, num_workers=2):
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_videos,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_videos,
    )
    return train_loader, val_loader


def count_trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_logits(model, images, attn_mask, use_downstream):
    return model(images, attn_mask)[1] if use_downstream else model(images, attn_mask)


def freeze_all(model):
    for p in model.parameters():
        p.requires_grad = False


def unfreeze_all(model):
    for p in model.parameters():
        p.requires_grad = True


def set_downstream_trainable(model: DAE_Downstream, mode: str):
    if mode in {"none", "full"}:
        unfreeze_all(model)
        print("Downstream mode: everything trainable")
        return

    freeze_all(model)

    if mode == "head_only":
        for p in model.classifier.parameters():
            p.requires_grad = True
        if getattr(model, "norm", None) is not None:
            for p in model.norm.parameters():
                p.requires_grad = True

    elif mode == "agg_only":
        for name in ["frame_proj", "transformer", "cls_token", "norm", "classifier", "attention"]:
            mod = getattr(model, name, None)
            if mod is None:
                continue
            if isinstance(mod, nn.Parameter):
                mod.requires_grad = True
            else:
                for p in mod.parameters():
                    p.requires_grad = True

    elif mode == "encoder_last4":
        for p in model.classifier.parameters():
            p.requires_grad = True
        if getattr(model, "norm", None) is not None:
            for p in model.norm.parameters():
                p.requires_grad = True

        if hasattr(model, "encoder") and hasattr(model.encoder, "blocks"):
            for blk in model.encoder.blocks[-4:]:
                for p in blk.parameters():
                    p.requires_grad = True

        if getattr(model.encoder, "norm", None) is not None:
            for p in model.encoder.norm.parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"Unknown downstream mode: {mode}")


def set_baseline_probe_mode(model: Baseline):
    freeze_all(model)
    for name, p in model.named_parameters():
        if not name.startswith("encoder"):
            p.requires_grad = True


def set_baseline_finetune_mode(model: Baseline):
    unfreeze_all(model)


def get_param_groups(model, use_downstream):
    backbone_prefix = "encoder" if use_downstream else "image_encoder"

    backbone_params, rest_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(backbone_prefix):
            backbone_params.append(p)
        else:
            rest_params.append(p)

    if use_downstream and not hasattr(model, "encoder"):
        raise ValueError("DAE_Downstream model does not expose `encoder`.")
    if not use_downstream and not hasattr(model, "image_encoder"):
        raise ValueError("Baseline model does not expose `image_encoder`.")

    return backbone_params, rest_params


def make_optimizer(model, use_downstream, lr, backbone_lr, weight_decay):
    backbone_params, rest_params = get_param_groups(model, use_downstream)

    param_groups = []
    if backbone_params:
        param_groups.append({
            "params": backbone_params,
            "lr": backbone_lr,
            "weight_decay": weight_decay,
        })
    if rest_params:
        param_groups.append({
            "params": rest_params,
            "lr": lr,
            "weight_decay": weight_decay,
        })

    if not param_groups:
        raise RuntimeError("No trainable parameters found.")

    return optim.AdamW(param_groups)


def make_scheduler(optimizer, t_max, min_lr):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, t_max),
        eta_min=min_lr,
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes, use_downstream):
    model.eval()
    total_loss, total_count = 0.0, 0
    ys, ps = [], []

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        logits = get_logits(model, images, attn_mask, use_downstream)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_count += labels.size(0)

        preds = torch.argmax(logits, dim=1)
        ys.append(labels.cpu().numpy())
        ps.append(preds.cpu().numpy())

    if not ys:
        return {
            "loss": 0.0,
            "acc": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "f1": 0.0,
        }

    ys = np.concatenate(ys)
    ps = np.concatenate(ps)

    acc = accuracy_score(ys, ps)

    if num_classes == 2:
        precision = precision_score(ys, ps, pos_label=1, zero_division=0)
        recall = recall_score(ys, ps, pos_label=1, zero_division=0)
        f1 = f1_score(ys, ps, pos_label=1, zero_division=0)

        cm = confusion_matrix(ys, ps, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        precision = precision_score(ys, ps, average="weighted", zero_division=0)
        recall = recall_score(ys, ps, average="weighted", zero_division=0)
        f1 = f1_score(ys, ps, average="weighted", zero_division=0)

        cm = confusion_matrix(ys, ps, labels=list(range(num_classes)))
        total = cm.sum()
        specs = []
        for c in range(num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            tn = total - tp - fp - fn
            specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        specificity = float(np.mean(specs))

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }

@torch.no_grad()
def evaluate_majority_vote(model, loader_frames, loader_videos, criterion, device, num_classes):
    model.eval()

    total_loss, total_count = 0.0, 0
    ys, ps = [], []

    # frame-level loss
    for batch in loader_frames:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[1].to(device, non_blocking=True).long()
        logits = model(images)
        
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_count += labels.size(0)

    # video-level predictions by majority vote
    for batch in loader_videos:
        images = batch[0].to(device, non_blocking=True)      # (B, T, C, H, W)
        labels = batch[2].to(device, non_blocking=True)      # (B,)
        attn_mask = batch[3].to(device, non_blocking=True)   # (B, T)

        B, T, C, H, W = images.shape
        images = images.view(B * T, C, H, W)

        logits = model(images)                 # (B*T, num_classes)
        preds = logits.argmax(dim=1).view(B, T)

        preds = preds.masked_fill(attn_mask == 0, -1)

        video_preds = []
        for b in range(B):
            valid = preds[b][preds[b] != -1]
            video_preds.append(torch.mode(valid).values)

        video_preds = torch.stack(video_preds)

        ys.append(labels.cpu().numpy())
        ps.append(video_preds.cpu().numpy())

    if not ys:
        return {
            "loss": 0.0,
            "acc": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "f1": 0.0,
        }

    ys = np.concatenate(ys)
    ps = np.concatenate(ps)

    acc = accuracy_score(ys, ps)

    if num_classes == 2:
        precision = precision_score(ys, ps, pos_label=1, zero_division=0)
        recall = recall_score(ys, ps, pos_label=1, zero_division=0)
        f1 = f1_score(ys, ps, pos_label=1, zero_division=0)

        cm = confusion_matrix(ys, ps, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        precision = precision_score(ys, ps, average="weighted", zero_division=0)
        recall = recall_score(ys, ps, average="weighted", zero_division=0)
        f1 = f1_score(ys, ps, average="weighted", zero_division=0)

        cm = confusion_matrix(ys, ps, labels=list(range(num_classes)))
        total = cm.sum()
        specs = []
        for c in range(num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            tn = total - tp - fp - fn
            specs.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
        specificity = float(np.mean(specs))

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }

def configure_training_mode(model, use_downstream, mode, probe_phase):
    if use_downstream:
        if probe_phase:
            set_downstream_trainable(model, "head_only")
        else:
            set_downstream_trainable(model, mode)
    else:
        if probe_phase:
            set_baseline_probe_mode(model)
        else:
            set_baseline_finetune_mode(model)


def train_one_fold(
    model,
    train_loader,
    val_loader,
    device,
    num_classes,
    use_downstream,
    mode,
    lr=1e-5,
    backbone_lr=5e-6,
    weight_decay=0.01,
    epochs=100,
    probe_epochs=3,
    patience=20,
    label_smoothing=0.1,
    wandb_run=None,
    train_loader_frames=None,
    val_loader_frames=None,
    video_aggregator=None
):
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    configure_training_mode(model, use_downstream, mode, probe_phase=(probe_epochs > 0))
    optimizer = make_optimizer(
        model=model,
        use_downstream=use_downstream,
        lr=lr,
        backbone_lr=0.0 if probe_epochs > 0 else backbone_lr,
        weight_decay=weight_decay,
    )
    scheduler = make_scheduler(optimizer, t_max=epochs, min_lr=lr * 0.1)

    trainable = count_trainable_params(model)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable/1e6:.2f}M / {total/1e6:.2f}M")

    best_metrics = {"f1": -1e9}
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_f1": []}
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        if probe_epochs > 0 and epoch == probe_epochs + 1:
            print(f"Finished probing. Switching training setup at epoch {epoch}.")
            configure_training_mode(model, use_downstream, mode, probe_phase=False)
            optimizer = make_optimizer(
                model=model,
                use_downstream=use_downstream,
                lr=lr,
                backbone_lr=backbone_lr,
                weight_decay=weight_decay,
            )
            scheduler = make_scheduler(
                optimizer,
                t_max=epochs - probe_epochs,
                min_lr=lr * 0.1,
            )
            print(f"Trainable params after switch: {count_trainable_params(model)/1e6:.2f}M")

        model.train()
        total_loss, total_count = 0.0, 0

        if video_aggregator == "majority_vote":
            for batch in train_loader_frames:
                images = batch[0].to(device, non_blocking=True)
                labels = batch[1].to(device, non_blocking=True).long()

                optimizer.zero_grad(set_to_none=True)
                logits = model(images)

                loss = train_criterion(logits, labels)

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss detected.")

                loss.backward()
                optimizer.step()

                total_loss += loss.item() * labels.size(0)
                total_count += labels.size(0)
        else:
            for batch in train_loader:
                images = batch[0].to(device, non_blocking=True)
                labels = batch[2].to(device, non_blocking=True)
                attn_mask = batch[3].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = get_logits(model, images, attn_mask, use_downstream)
                loss = train_criterion(logits, labels)

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss detected.")

                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total_count += labels.size(0)

        scheduler.step()

        train_loss = total_loss / max(total_count, 1)
        if video_aggregator == "majority_vote":
            val_metrics = evaluate_majority_vote(
                model=model,
                loader_frames=val_loader_frames,
                loader_videos=val_loader,
                criterion=val_criterion,
                device=device,
                num_classes=num_classes,
            )
        else:
            val_metrics = evaluate(
                model=model,
                loader=val_loader,
                criterion=val_criterion,
                device=device,
                num_classes=num_classes,
                use_downstream=use_downstream,
            )

        phase = "probe" if probe_epochs > 0 and epoch <= probe_epochs else ("finetune" if use_downstream else "train")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_f1"].append(val_metrics["f1"])

        log_row = {
            "epoch": epoch,
            "phase": phase,
            "train/loss": train_loss,
            "val/loss": val_metrics["loss"],
            "val/acc": val_metrics["acc"],
            "val/precision": val_metrics["precision"],
            "val/recall": val_metrics["recall"],
            "val/specificity": val_metrics["specificity"],
            "val/f1": val_metrics["f1"],
            "lr": optimizer.param_groups[-1]["lr"],
            "backbone_lr": optimizer.param_groups[0]["lr"],
        }

        print(
            f"epoch {epoch:03d} | phase {phase} | "
            f"train_loss {train_loss:.4f} | "
            f"val_loss {val_metrics['loss']:.4f} | "
            f"val_acc {val_metrics['acc']:.4f} | "
            f"val_prec {val_metrics['precision']:.4f} | "
            f"val_rec {val_metrics['recall']:.4f} | "
            f"val_spec {val_metrics['specificity']:.4f} | "
            f"val_f1 {val_metrics['f1']:.4f}"
        )

        if wandb_run is not None:
            wandb_run.log(log_row)

        if val_metrics["f1"] > best_metrics["f1"]:
            best_metrics = deepcopy(val_metrics)
            best_metrics["best_epoch"] = epoch
            best_metrics["best_phase"] = phase
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            print("✓ New best model!")
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered after {patience} epochs without improvement.")
            break

    return best_metrics, best_state, history


def build_model_from_ckpt(ckpt_dir, fold, device, num_classes_new):
    ckpt_path = os.path.join(ckpt_dir, f"fold_{fold}", "best.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt

    with open(os.path.join(ckpt_dir, "config.json")) as f:
        cfg = json.load(f)

    model = DAE_Downstream(
        encoder_model_cfg=cfg["model_cfg"],
        embedding_dim=cfg["embedding_dim"],
        num_classes=cfg.get("num_classes", num_classes_new),
        img_size=cfg["img_size"],
        freeze_backbone=cfg.get("freeze_backbone", True),
        state_dict_path=cfg.get("state_dict_path"),
        patch_agg=cfg.get("patch_aggregation", cfg.get("patch_agg")),
    ).to(device)

    missing, unexpected = model.load_state_dict(state, strict=True)
    print("loaded ckpt. missing:", len(missing), "unexpected:", len(unexpected))

    in_dim = model.classifier.in_features
    model.classifier = nn.Linear(in_dim, num_classes_new).to(device)

    return model, cfg


def build_baseline_model(args, device, num_classes):
    return Baseline(
        num_classes=num_classes,
        backbone=args.backbone,
        video_aggregator=args.video_aggregator,
        hierarchical=None,
    ).to(device)


def make_transforms(img_size):
    train_tf = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
        T.RandomApply([T.RandomResizedCrop(img_size, scale=(0.7, 1.0))], p=0.8),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.RandomRotation(degrees=10)], p=0.8),
        T.ToTensor(),
        T.Lambda(lambda x: add_speckle_noise(x) if random.random() < 0.8 else x),
        T.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])

    val_tf = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])
    return train_tf, val_tf


def init_wandb(args, exp_name):
    if args.wandb_mode == "disabled":
        return None

    wandb_kwargs = {
        "project": args.wandb_project,
        "entity": args.wandb_entity,
        "group": args.wandb_group,
        "config": vars(args),
        "mode": args.wandb_mode,
        "name": exp_name,
    }

    tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
    if tags:
        wandb_kwargs["tags"] = tags

    return wandb.init(**wandb_kwargs)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--labels_csv", type=str, default="/l/users/alya.almsouti/COVID-BLUES/data_labels.csv")
    ap.add_argument("--frame_root_dir", type=str, default="/l/users/alya.almsouti/COVID-BLUES")
    ap.add_argument("--task", type=str, choices=["severity", "covid"], required=True)

    ap.add_argument("--exp_dir", type=str, default=None)
    ap.add_argument("--backbone", type=str, default=None)
    ap.add_argument("--video_aggregator", type=str, default=None)

    ap.add_argument(
        "--mode",
        type=str,
        default="head_only",
        choices=["none", "head_only", "agg_only", "encoder_last4", "full"],
    )

    ap.add_argument("--out_dir", type=str, default="/l/users/alya.almsouti/finetune_runs")
    ap.add_argument("--max_len", type=int, default=150)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=2)

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--probe_epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--backbone_lr", type=float, default=5e-6)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--label_smoothing", type=float, default=0.1)

    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--wandb_project", type=str, default="dae-finetune")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_tags", type=str, default="")
    ap.add_argument("--wandb_mode", type=str, default="disabled", choices=["online", "offline", "disabled"])

    args = ap.parse_args()
    seed_everything(args.seed)

    if args.exp_dir is None and (args.backbone is None or args.video_aggregator is None):
        raise ValueError("When --exp_dir is not provided, you must provide --backbone and --video_aggregator.")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("device:", device)

    labels_df = pd.read_csv(args.labels_csv)
    splits_df = labels_df

    if args.task == "severity":
        label_col, num_classes = "severity_label", 4
    else:
        label_col, num_classes = "covid_label", 2

    folds = sorted(splits_df["fold"].unique().tolist())
    train_tf, val_tf = make_transforms(args.img_size)

    use_downstream = args.exp_dir is not None
    exp_name = f"finetuned_{args.mode}" if use_downstream else f"{args.backbone}_{args.video_aggregator}"

    exp_root = Path(args.out_dir) / args.task / exp_name
    exp_root.mkdir(parents=True, exist_ok=True)

    wandb_run = init_wandb(args, exp_name)
    all_fold_results = []

    for fold in folds:
        print(f"\n===== FOLD {fold} / {len(folds)} =====")

        val_ids = splits_df[splits_df["fold"] == fold]["Patient_Zone_ID"].tolist()
        train_ids = splits_df[splits_df["fold"] != fold]["Patient_Zone_ID"].tolist()

        train_ds = GroupedVideoDataset(
            root_dir=args.frame_root_dir,
            patients_list=train_ids,
            labels_df=labels_df,
            max_len=args.max_len,
            transform=train_tf,
            label_col=label_col,
            num_classes=num_classes,
        )
        val_ds = GroupedVideoDataset(
            root_dir=args.frame_root_dir,
            patients_list=val_ids,
            labels_df=labels_df,
            max_len=args.max_len,
            transform=val_tf,
            label_col=label_col,
            num_classes=num_classes,
        )

        print("train/val:", len(train_ds), len(val_ds))
        train_loader, val_loader = build_loaders(
            train_ds, val_ds, batch_size=args.batch_size, num_workers=args.num_workers
        )

        train_loader_frames=None
        val_loader_frames = None

        if not use_downstream and args.video_aggregator == "majority_vote":
            train_ds_frames = FrameDataset(
                args.frame_root_dir,
                train_ids,
                labels_df,
                label_col=label_col,
                transform=train_tf,
            )
            val_ds_frames = FrameDataset(
                args.frame_root_dir,
                val_ids,
                labels_df,
                label_col=label_col,
                transform=val_tf,
            )

            train_loader_frames = DataLoader(
                train_ds_frames,
                batch_size=32,
                shuffle=True,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False,
            )
            val_loader_frames = DataLoader(
                val_ds_frames,
                batch_size=32,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False,
            )

        if use_downstream:
            model, pretrained_cfg = build_model_from_ckpt(args.exp_dir, fold, device, num_classes)
        else:
            model = build_baseline_model(args, device, num_classes)
            pretrained_cfg = {
                "backbone": args.backbone,
                "video_aggregator": args.video_aggregator,
                "source": "baseline",
            }

        fold_dir = exp_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        run_cfg = {
            "args": vars(args),
            "derived": {
                "fold": int(fold),
                "label_col": label_col,
                "num_classes": int(num_classes),
                "device": str(device),
                "use_downstream": use_downstream,
            },
            "model_cfg": pretrained_cfg,
        }
        save_json(run_cfg, fold_dir / "config.json")

        best_metrics, best_state, history = train_one_fold(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            num_classes=num_classes,
            use_downstream=use_downstream,
            mode=args.mode,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            probe_epochs=args.probe_epochs,
            patience=args.patience,
            label_smoothing=args.label_smoothing,
            wandb_run=wandb_run,
            train_loader_frames=train_loader_frames,
            val_loader_frames=val_loader_frames,
            video_aggregator=args.video_aggregator,
        )

        save_payload = {
            "best_metrics": best_metrics,
            "model_state": best_state,
            "cfg": pretrained_cfg,
            "history": history,
            "fold": int(fold),
            "task": args.task,
            "mode": args.mode,
            "use_downstream": use_downstream,
        }
        torch.save(save_payload, fold_dir / "best.pt")

        print("saved:", fold_dir / "best.pt")
        print("BEST:", best_metrics)

        all_fold_results.append({"fold": int(fold), **best_metrics})

        if wandb_run is not None:
            wandb_run.log({f"fold/{fold}/best_f1": best_metrics["f1"]})
            wandb_run.log({f"fold/{fold}/best_acc": best_metrics["acc"]})

    mean_f1 = float(np.mean([r["f1"] for r in all_fold_results])) if all_fold_results else 0.0
    mean_acc = float(np.mean([r["acc"] for r in all_fold_results])) if all_fold_results else 0.0

    summary = {
        "task": args.task,
        "mode": args.mode,
        "folds": folds,
        "per_fold": all_fold_results,
        "mean": {"f1": mean_f1, "acc": mean_acc},
    }
    save_json(summary, exp_root / "summary.json")

    print("\n==== CV SUMMARY ====")
    print(summary)

    if wandb_run is not None:
        wandb_run.summary["cv/mean_f1"] = mean_f1
        wandb_run.summary["cv/mean_acc"] = mean_acc
        wandb.finish()


if __name__ == "__main__":
    main()