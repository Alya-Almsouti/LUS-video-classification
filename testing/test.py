#!/usr/bin/env python3
import os
import argparse
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms as T
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    balanced_accuracy_score,
    accuracy_score,
)
import matplotlib.pyplot as plt
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

# --- your modules ---
from datasets.dataset import GroupedVideoDataset, collate_videos
from models.model_vit import HicoTransfromer
from models.model import Hico1DCNN
from models.model_vit_radon import HicoTransfromerRadon

from tqdm import tqdm

def build_transforms(img_size: int):
    return T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
            T.ToTensor(),
            T.Normalize(
                mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
                std=torch.tensor(IMAGENET_DEFAULT_STD),
            ),
        ]
    )

class MultiSampleWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset, K):
        self.dataset = dataset
        self.K = K
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        # your dataset returns: (video, something, label, attn)
        samples = [self.dataset[idx] for _ in range(self.K)]
        vids, labels,ids = zip(*samples)
        return torch.stack(vids), labels[0], ids[0]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on test split")
    parser.add_argument(
        "--folder", required=True, type=str, help="Folder containing best.pt and config.json"
    )
    parser.add_argument(
        "--set", type=str, default="val", help="Dataset split to evaluate"
    )
    parser.add_argument(
        "--maxlen", type=int, default=25, help="Dataset maxlen"
    )
    parser.add_argument(
        "--multiple_passes", type=bool, default=False,
    )

    args = parser.parse_args()
    
    ckpt_path = os.path.join(args.folder, "best.pt")
    config_path = os.path.join(args.folder, "config.json")

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Load config.json
    with open(config_path, "r") as f:
        cfg = json.load(f)

    # Merge cfg into args
    for k, v in cfg.items():
        setattr(args, k, v)
    if 'backbone' not in args:
        setattr(args, 'backbone', 'hico')
    if 'add_new_dropout_layer' not in args:
        setattr(args, 'add_new_dropout_layer', True)
    device = torch.device(args.device)
    test_dir = os.path.join(args.dataset_root, args.set)
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    # Output dir: default next to checkpoint
    K = 7
    args.out_dir = os.path.join(args.folder, f"{args.set}_results")
    if args.multiple_passes:
        args.out_dir = os.path.join(args.folder, f"{args.set}_results_k_{K}")
    os.makedirs(args.out_dir, exist_ok=True)

    # Dataset + loader
    test_tf = build_transforms(args.img_size)
    test_set = GroupedVideoDataset(test_dir, args.max_len,num_classes=args.num_classes, transform=test_tf, get_radon=args.add_radon)
    print('set len: ', len(test_set))
    if args.multiple_passes:
        test_set_k = MultiSampleWrapper(test_set, K)
        test_loader = torch.utils.data.DataLoader(
            test_set_k,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            drop_last=False, 
        )
    else:
        test_loader = DataLoader(
            test_set,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_videos,
            pin_memory=True,
            drop_last=False,
        )

    # Build model
    if args.model == "transformer":
        model = HicoTransfromer(
            state_dict_path=args.state_dict_path,
            embedding_dim=args.embedding_dim,
            num_classes=args.num_classes,
            nhead=args.nhead,
            num_layers=args.num_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            freeze_image_encoder=args.freeze_backbone,
            backbone=args.backbone,
            add_new_dropout_layer=args.add_new_dropout_layer
        )
    elif args.model == 'transformer_with_radon':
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
            use_separate_transformer=cfg['use_separate_transformer']
        )
    else:
        model = Hico1DCNN(
            embedding_dim=args.embedding_dim,
            num_classes=args.num_classes,
            freeze_image_encoder=args.freeze_backbone,
        )
    model.to(device)
    print('max len: ', args.max_len)
    # Load checkpoint (weights only)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device)
    state_dict = ckpt["model_state"]
    # new_state_dict = {}
    # for k, v in state_dict.items():
    #     if k == "head.weight":
    #         new_state_dict["head.1.weight"] = v
    #     elif k == "head.bias":
    #         new_state_dict["head.1.bias"] = v
    #     else:
    #         new_state_dict[k] = v
    # state_dict = new_state_dict
    # Load with strict=False if needed
    missing, unexpected =model.load_state_dict(state_dict, strict=False)
    # missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if missing or unexpected:
        print(f"[Warn] Missing keys: {missing}")
        print(f"[Warn] Unexpected keys: {unexpected}")

    # Inference
    model.eval()
    all_preds, all_labels = [], []

    if args.multiple_passes:
        num_predictions = []
        completely_correct, majority_correct, minority_correct, completely_incorrect = [],[],[],[]
    for batch in tqdm(test_loader):
        images = batch[0].to(device, non_blocking=True)
        if args.multiple_passes:
            labels = batch[1].to(device, non_blocking=True)
            ids = batch[2][0]
            images =images.squeeze(0)

            attn_mask = torch.ones(
                images.size(0), images.size(1), 
                dtype=torch.long,               
                device=device
            )
        else:
            labels = batch[2].to(device, non_blocking=True)
            attn_mask = batch[3].to(device, non_blocking=True)

        if args.add_radon == True:
            radon_values = batch[-1].to(device, non_blocking=True)
            logits = model(images,radon_values, attn_mask)
        else:
            logits = model(images, attn_mask)

        preds = logits.argmax(dim=1)
        # print(preds)

        if args.multiple_passes:
            pred = torch.bincount(preds).argmax()
            unique_preds = torch.unique(preds)
            num_unique = unique_preds.numel()
            print(preds, labels, num_unique, pred)
            num_predictions.append(num_unique)

            to_append = [ids,pred.detach().cpu().item(),labels.detach().cpu().item()]
            if pred==labels:
                if num_unique == 1:
                    print('corect completely')
                    completely_correct.append(to_append)
                else:
                    print('corect majprity')
                    majority_correct.append(to_append)
            if pred != labels:
                if labels in unique_preds:
                    print('corect minoroty')
                    minority_correct.append(to_append)
                else:
                    print('incorrect completely')
                    completely_incorrect.append(to_append)
            

            all_preds.append(pred.detach().cpu())
            all_labels.append(labels.detach().cpu())
        else:
            all_preds.extend(preds.detach().cpu().tolist())
            all_labels.extend(labels.detach().cpu().tolist())

    if args.multiple_passes:
        data = {
            "completely_correct": completely_correct,
            "majority_correct": majority_correct,
            "minority_correct": minority_correct,
            "completely_incorrect": completely_incorrect,
        }

        # Save to disk
        json_path = os.path.join(args.out_dir, "results.json")
        with open(json_path, "w") as f:
            json.dump(data, f, indent=4)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    bacc = balanced_accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    f1_weighted = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    cls_report = classification_report(
        all_labels, all_preds, digits=4, zero_division=0
    )

    # Confusion matrix with classes 0..(num_classes-1)
    labels = list(range(args.num_classes))
    cm = confusion_matrix(all_labels, all_preds, labels=labels)

    sums = cm.sum(axis=1, keepdims=True)
    norm_cm = cm / sums
    print("Row sums:", sums.ravel())
    print("Normalized matrix:\n", norm_cm)

    # Plot and save the new confusion matrix heatmap
    plt.figure(figsize=(8, 8))
    im = plt.imshow(norm_cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Normalized Confusion Matrix")
    plt.colorbar(im, fraction=0.046, pad=0.04)

    num_classes = cm.shape[0]
    num_classes = cm.shape[0]
    for i in range(num_classes):
        for j in range(num_classes):
            value = norm_cm[i, j]
            plt.text(
                j, i, f"{value:.2f}", 
                ha="center", va="center", 
                color="black", 
                fontsize=12, fontweight="bold"
            )
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, tick_marks, rotation=45, ha="right")
    plt.yticks(tick_marks, tick_marks)

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    # Save to output directory
    cm_png = os.path.join(args.out_dir, "confusion_matrix_normalized.png")
    plt.savefig(cm_png, dpi=200)
    plt.close()
    # Save artifacts

    # 2) confusion matrix heatmap (PNG)
    plt.figure(figsize=(8, 8))
    im = plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(args.num_classes)
    plt.xticks(tick_marks, tick_marks, rotation=45, ha="right")
    plt.yticks(tick_marks, tick_marks)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    cm_png = os.path.join(args.out_dir, "confusion_matrix.png")
    plt.savefig(cm_png, dpi=200)
    plt.close()

    # 3) metrics.txt
    metrics_txt = os.path.join(args.out_dir, "metrics.txt")
    with open(metrics_txt, "w") as f:
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Checkpoint: {ckpt_path}\n")
        f.write(f"Test samples: {len(all_labels)}\n\n")
        f.write("Overall Metrics:\n")
        f.write(f"- Accuracy:           {acc:.6f}\n")
        f.write(f"- Balanced Accuracy:  {bacc:.6f}\n")
        f.write(f"- F1 (macro):         {f1_macro:.6f}\n")
        f.write(f"- F1 (weighted):      {f1_weighted:.6f}\n\n")
        if args.multiple_passes:
            f.write(f"- K:               {K}\n")
            f.write(f"- Average number of predictions per video:  {np.mean(np.array(num_predictions)):.6f} ± {np.std(np.array(num_predictions)):.6f}\n\n")
        f.write("Classification Report:\n")
        f.write(cls_report)
        f.write("\n")
    np.save(f"{args.out_dir}/confusion_matrix.npy", cm)
    # 4) (optional) raw preds file
    # preds_csv = os.path.join(args.out_dir, "preds.csv")
    # np.savetxt(preds_csv, np.vstack([all_labels, all_preds]).T, fmt="%d", delimiter=",", header="y_true,y_pred", comments="")

    
    print("[DONE]")



if __name__ == "__main__":
    main()
