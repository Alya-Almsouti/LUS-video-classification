import os
import json
import argparse
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import torchvision.transforms.v2 as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
import wandb
from models.autoencoder_downstream import DAE_Downstream
from video_datasets.dataset import GroupedVideoDataset,collate_videos


# -------------------------
# Utils
# -------------------------
def seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def build_loaders(train_ds, val_ds, batch_size=2, num_workers=2):
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=False, collate_fn = collate_videos
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False, collate_fn=collate_videos
    )
    return train_loader, val_loader


# -------------------------
# Freezing modes
# -------------------------
def set_mode_trainable(model: DAE_Downstream, mode: str):
    """
    mode:
      - head_only: train only classifier (+norm if exists)
      - agg_only: freeze encoder, train aggregator-related modules + classifier
    """
    if mode == 'none':
        for p in model.parameters():
            p.requires_grad = True
        print('keep everything trainable')
        return
    for p in model.parameters():
        p.requires_grad = False

    if mode == "head_only":
        for p in model.classifier.parameters():
            p.requires_grad = True
        if hasattr(model, "norm") and model.norm is not None:
            for p in model.norm.parameters():
                p.requires_grad = True

    elif mode == "agg_only":
        # keep encoder frozen; train aggregator + head (names depend on your model)
        train_names = ["frame_proj", "transformer", "cls_token", "norm", "classifier", "attention"]
        for name in train_names:
            if not hasattr(model, name):
                continue
            mod = getattr(model, name)
            if mod is None:
                continue
            if isinstance(mod, nn.Parameter):
                mod.requires_grad = True
            else:
                for p in mod.parameters():
                    p.requires_grad = True
    elif mode == "encoder_last4":
    # head trainable
        for p in model.classifier.parameters():
            p.requires_grad = True
        if hasattr(model, "norm") and model.norm is not None:
            for p in model.norm.parameters():
                p.requires_grad = True

        # unfreeze last 4 ViT blocks in timm encoder
        for blk in model.encoder.blocks[-4:]:
            for p in blk.parameters():
                p.requires_grad = True
        if hasattr(model.encoder, "norm") and model.encoder.norm is not None:
            for p in model.encoder.norm.parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"Unknown mode: {mode}")


# -------------------------
# Eval / Train
# -------------------------
@torch.no_grad()
def evaluate(model, loader, device, num_classes: int):
    model.eval()
    ys, ps = [], []
    total_loss = 0.0
    n = 0
    ce = nn.CrossEntropyLoss()

    for batch in loader:
        images = batch[0].to(device, non_blocking=True)
        labels = batch[2].to(device, non_blocking=True)
        attn_mask = batch[3].to(device, non_blocking=True)

        _, logits = model(images, attn_mask)
        loss = ce(logits, labels)

        total_loss += loss.item() * labels.size(0)
        n += labels.size(0)

        pred = torch.argmax(logits, dim=1)
        ys.append(labels.detach().cpu().numpy())
        ps.append(pred.detach().cpu().numpy())

    ys = np.concatenate(ys) if len(ys) else np.array([])
    ps = np.concatenate(ps) if len(ps) else np.array([])

    if len(ys) == 0:
        return {
            "loss": 0.0, "acc": 0.0,
            "precision": 0.0, "recall": 0.0, "specificity": 0.0,
            "f1": 0.0
        }

    acc = accuracy_score(ys, ps)

    if num_classes == 2:
        # binary: treat label '1' as positive
        precision = precision_score(ys, ps, pos_label=1, zero_division=0)
        recall = recall_score(ys, ps, pos_label=1, zero_division=0)
        f1 = f1_score(ys, ps, pos_label=1, zero_division=0)

        # specificity = TN / (TN + FP)
        cm = confusion_matrix(ys, ps, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    else:
        # multiclass: use weighted averages (common "normal" alternative to macro)
        precision = precision_score(ys, ps, average="weighted", zero_division=0)
        recall = recall_score(ys, ps, average="weighted", zero_division=0)
        f1 = f1_score(ys, ps, average="weighted", zero_division=0)

        # specificity isn't uniquely defined for multiclass; use macro one-vs-rest specificity
        cm = confusion_matrix(ys, ps, labels=list(range(num_classes)))
        specs = []
        total = cm.sum()
        for c in range(num_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            tn = total - (tp + fp + fn)
            specs.append((tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
        specificity = float(np.mean(specs))

    return {
        "loss": total_loss / max(n, 1),
        "acc": acc,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
    }


def train_one_fold(
    model,
    train_loader,
    val_loader,
    device,
    num_classes: int,
    mode: str,
    lr=1e-4,
    weight_decay=0.01,
    epochs=10,
    probe_epochs=0,
    wandb_run=None,
):
    ce = nn.CrossEntropyLoss()

    def make_optimizer():
        params = [p for p in model.parameters() if p.requires_grad]
        if len(params) == 0:
            raise RuntimeError("No trainable parameters. Check your freezing mode / model modules.")
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    # -------------------------
    # Stage 1: linear probe
    # -------------------------
    if probe_epochs > 0:
        print(f"Starting linear probe for {probe_epochs} epochs")
        set_mode_trainable(model, "head_only")
    else:
        set_mode_trainable(model, mode)

    opt = make_optimizer()

    best = {"f1": -1e9}
    best_state = None

    for epoch in range(1, epochs + 1):
        # switch from probe -> requested mode
        if probe_epochs > 0 and epoch == probe_epochs + 1:
            print(f"Finished probe stage. Switching to mode='{mode}'")
            set_mode_trainable(model, mode)
            opt = make_optimizer()  # rebuild optimizer with newly trainable params

        model.train()
        total_loss = 0.0
        n = 0

        for batch in train_loader:
            images = batch[0].to(device, non_blocking=True)
            labels = batch[2].to(device, non_blocking=True)
            attn_mask = batch[3].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            _, logits = model(images, attn_mask)
            loss = ce(logits, labels)
            loss.backward()
            opt.step()

            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)

        tr_loss = total_loss / max(n, 1)
        val_metrics = evaluate(model, val_loader, device, num_classes=num_classes)

        current_phase = "probe" if (probe_epochs > 0 and epoch <= probe_epochs) else mode

        log_row = {
            "epoch": epoch,
            "phase": current_phase,
            "train/loss": tr_loss,
            "val/loss": val_metrics["loss"],
            "val/acc": val_metrics["acc"],
            "val/precision": val_metrics["precision"],
            "val/recall": val_metrics["recall"],
            "val/specificity": val_metrics["specificity"],
            "val/f1": val_metrics["f1"],
        }

        print(
            f"epoch {epoch:03d} | phase {current_phase} | "
            f"train_loss {tr_loss:.4f} | "
            f"val_loss {val_metrics['loss']:.4f} | val_acc {val_metrics['acc']:.4f} | "
            f"val_prec {val_metrics['precision']:.4f} | val_rec {val_metrics['recall']:.4f} | "
            f"val_spec {val_metrics['specificity']:.4f} | val_f1 {val_metrics['f1']:.4f}"
        )

        if wandb_run is not None:
            wandb_run.log(log_row)

        if val_metrics["f1"] > best["f1"]:
            best = deepcopy(val_metrics)
            best["best_epoch"] = epoch
            best["best_phase"] = current_phase
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    return best, best_state


# -------------------------
# Model build
# -------------------------
def build_model_from_ckpt(ckpt_dir: str,fold:int, device: torch.device, num_classes_new: int, mode:str):
    """
    Loads ckpt, builds DAE_Downstream using config inside ckpt if available.
    Replaces classifier with correct num_classes AFTER loading weights.
    """
    ckpt_path = os.path.join(ckpt_dir, f"fold_{fold}", 'best.pt')
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only = True)

    # Common patterns: ckpt may contain model_state + cfg, or may be raw state_dict
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt

    # Try to pull config if you saved it previously
    cfg = None
    cfg_path = os.path.join(ckpt_dir, 'config.json')
    with open(cfg_path) as f :
        cfg = json.load(f)

    if cfg is None:
        raise ValueError(
            "Checkpoint does not contain cfg/config. "
            "Either re-save your previous best.pt with cfg, or pass a JSON config and load it here."
        )

    # Build model
    model = DAE_Downstream(
        encoder_model_cfg=cfg["model_cfg"],
        embedding_dim=cfg["embedding_dim"],
        num_classes=cfg.get("num_classes", num_classes_new),  # temporary; we replace head below
        img_size=cfg["img_size"],
        freeze_backbone=cfg.get("freeze_backbone", True),
        state_dict_path=cfg.get("state_dict_path", None),
        patch_agg=cfg.get("patch_aggregation", cfg.get("patch_agg", None)),
    ).to(device)

    if mode != 'none':
        missing, unexpected = model.load_state_dict(state, strict=True)
        print("loaded ckpt. missing:", len(missing), "unexpected:", len(unexpected))

    # Replace classifier for the NEW task
    in_dim = model.classifier.in_features
    model.classifier = nn.Linear(in_dim, num_classes_new).to(device)

    return model, cfg


# -------------------------
# Main: folds training
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", type=str, default="/l/users/alya.almsouti/COVID-BLUES/data_labels.csv",
                    help="csv with Patient_Zone_ID, frames_path, severity_label, covid_label")
    ap.add_argument("--splits_csv", type=str, default="splits.csv",
                    help="csv with Patient_Zone_ID and splits (0..K-1)")
    ap.add_argument("--frame_root_dir", type=str, default="/l/users/alya.almsouti/COVID-BLUES")
    ap.add_argument("--task", type=str, choices=["severity", "covid"], required=True)

    ap.add_argument("--mode", type=str, choices=["none","head_only", "agg_only", "encoder_last4"], required=True)
    # multitask_withmaskloss_20260227_115255
    ap.add_argument("--exp_dir", type=str, required=True, help="best.pt from previous run that includes cfg/config")
    ap.add_argument("--out_dir", type=str, default="/l/users/alya.almsouti/finetune_runs")

    ap.add_argument("--max_len", type=int, default=150)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=2)

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=0.01)

    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument(
        "--probe_epochs",
        type=int,
        default=0,
        help="Train only the linear head for N epochs before switching to --mode"
    )

    # folds control
    # ap.add_argument("--train_all_folds", action="store_true",
    #                 help="If set, trains all folds found in splits.csv")
    # ap.add_argument("--fold", type=int, default=0,
    #                 help="Used only if --train_all_folds is not set")

    # wandb
    ap.add_argument("--wandb_project", type=str, default="dae-finetune")
    ap.add_argument("--wandb_entity", type=str, default=None)
    ap.add_argument("--wandb_group", type=str, default=None)
    ap.add_argument("--wandb_tags", type=str, default="", help="comma-separated tags")
    ap.add_argument("--wandb_mode", type=str, default="online", choices=["online", "offline", "disabled"])
    args = ap.parse_args()

    seed_everything(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print("device:", device)

    labels_df = pd.read_csv(args.labels_csv)
    splits_df = pd.read_csv(args.labels_csv)

    # task settings
    if args.task == "severity":
        label_col = "severity_label"
        num_classes = 4
    else:
        label_col = "covid_label"
        num_classes = 2

    # folds list
    # if args.train_all_folds:
    folds = sorted(splits_df["fold"].unique().tolist())
    # else:
    #     folds = [args.fold]

    # transforms
    train_tf = T.Compose([
        T.Resize((args.img_size, args.img_size), interpolation=str_to_pil_interp("bicubic")),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.RandomRotation(degrees=10)], p=0.5),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])
    val_tf = T.Compose([
        T.Resize((args.img_size, args.img_size), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    # experiment root
    probed = "_with_probing" if args.probe_epochs > 0 else ""
    exp_root = Path(args.out_dir) / args.task / f"{args.mode}{probed}"
    exp_root.mkdir(parents=True, exist_ok=True)

    # init wandb once (log per-fold + aggregate)
    wandb_run = None
    if args.wandb_mode != "disabled":
        wandb_kwargs = dict(
            project=args.wandb_project,
            entity=args.wandb_entity,
            group=args.wandb_group,
            config=vars(args),
            mode=args.wandb_mode,
        )
        tags = [t.strip() for t in args.wandb_tags.split(",") if t.strip()]
        if tags:
            wandb_kwargs["tags"] = tags
        wandb_run = wandb.init(**wandb_kwargs)

    all_fold_results = []

    for fold in folds:
        print(f"\n===== FOLD {fold} / {len(folds)} =====")

        val_ids = splits_df[splits_df["fold"] == fold]["Patient_Zone_ID"].tolist()
        train_ids = splits_df[splits_df["fold"] != fold]["Patient_Zone_ID"].tolist()

        # Dataset: assumes GroupedVideoDataset can be constructed like this.
        # If your signature differs, adjust HERE.
        train_ds = GroupedVideoDataset(
            root_dir = args.frame_root_dir,
            patients_list=train_ids,
            labels_df=labels_df,
            max_len=args.max_len,
            transform=train_tf,
            label_col=label_col,
            num_classes=num_classes
        )
        val_ds = GroupedVideoDataset(
            root_dir = args.frame_root_dir,
            patients_list=val_ids,
            labels_df=labels_df,
            max_len=args.max_len,
            transform=val_tf,
            label_col=label_col,
            num_classes=num_classes
        )

        print("train/val:", len(train_ds), len(val_ds))
        train_loader, val_loader = build_loaders(
            train_ds, val_ds, batch_size=args.batch_size, num_workers=args.num_workers
        )

        # Model
        model, pretrained_cfg = build_model_from_ckpt(args.exp_dir, fold, device, num_classes_new=num_classes, mode=args.mode)
 

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"trainable params: {trainable/1e6:.2f}M / total {total/1e6:.2f}M")

        def count_trainable(m):
            return sum(p.numel() for p in m.parameters() if p.requires_grad)

        print("trainable total:", count_trainable(model))
        for i, blk in enumerate(model.encoder.blocks):
            t = count_trainable(blk)
            if t > 0:
                print("trainable block", i, "params:", t)

        # Fold output dir
        fold_dir = exp_root / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        # Save config (args + derived + pretrained config)
        run_cfg = {
            "args": vars(args),
            "derived": {
                "fold": int(fold),
                "label_col": label_col,
                "num_classes": int(num_classes),
                "device": str(device),
            },
            "pretrained_cfg": pretrained_cfg,
        }
        save_json(run_cfg, fold_dir / "config.json")

        # Train
        best_metrics, best_state = train_one_fold(
            model, train_loader, val_loader, device,
            num_classes=num_classes,
            mode=args.mode,
            lr=args.lr,
            weight_decay=args.weight_decay,
            epochs=args.epochs,
            probe_epochs=args.probe_epochs,
            wandb_run=wandb_run
        )

        # Save best
        save_payload = {
            "best_metrics": best_metrics,
            "model_state": best_state,
            "cfg": pretrained_cfg,   # keep cfg inside for future reuse
            "fold": int(fold),
            "task": args.task,
            "mode": args.mode,
        }
        torch.save(save_payload, fold_dir / "best.pt")
        print("saved:", fold_dir / "best.pt")
        print("BEST:", best_metrics)

        # log fold summary to wandb
        fold_summary = {"fold": int(fold), **best_metrics}
        all_fold_results.append(fold_summary)
        if wandb_run is not None:
            wandb_run.log({f"fold/{fold}/best_f1": best_metrics["f1"]})
            wandb_run.log({f"fold/{fold}/best_acc": best_metrics["acc"]})

    # Aggregate summary
    # (simple mean over folds)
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