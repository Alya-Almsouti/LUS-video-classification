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

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on test split")
    parser.add_argument(
        "--folder", required=True, type=str, help="Folder containing best.pt and config.json"
    )
    parser.add_argument(
        "--set", type=str, default="train", help="Dataset split to evaluate"
    )

    args = parser.parse_args()

    epochs = [1, 5, 10, 30]
    ckpt_paths = []
    for epoch in epochs:
        ckpt_paths.append(os.path.join(args.folder, f"epoch_{epoch}.pt"))
    ckpt_paths.append(os.path.join(args.folder, "last.pt"))

    config_path = os.path.join(args.folder, "config.json")
    # if not os.path.isfile(ckpt_path):
    #     raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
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

    test_dir = os.path.join(args.dataset_root, args.set)
    if not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Test directory not found: {test_dir}")
    test_tf = build_transforms(args.img_size)
    test_set = GroupedVideoDataset(test_dir, args.max_len,num_classes=args.num_classes, transform=test_tf)

    device = torch.device(args.device)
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
    else:
        model = Hico1DCNN(
            embedding_dim=args.embedding_dim,
            num_classes=args.num_classes,
            freeze_image_encoder=args.freeze_backbone,
        )
    model.to(device)
    if args.set == 'train':

        indicies = [0,854,1054,1105,1169]
    else:
        indicies = [0, 162, 203, 218, 239]
    emb_list = [[] for _ in range(5)]
    args.folder = os.path.join(args.folder, "analysis")
    save_dir = os.path.join(args.folder,args.set,"frames")
    os.makedirs(save_dir, exist_ok=True)    
    for i, sd_path in enumerate(ckpt_paths):
        print("hello")
        ckpt = torch.load(sd_path, map_location=device)
        state_dict = ckpt["model_state"]
        missing, unexpected =model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"[Warn] Missing keys: {missing}")
            print(f"[Warn] Unexpected keys: {unexpected}")
        model.eval()

        for idx, j in enumerate(indicies):
            images, label, vid_id = test_set[j]
            frame0 = images[0]  # [C,H,W] BEFORE unsqueeze
            mean = torch.tensor(IMAGENET_DEFAULT_MEAN, device=frame0.device).view(3, 1, 1)
            std = torch.tensor(IMAGENET_DEFAULT_STD, device=frame0.device).view(3, 1, 1)
            frame0_denorm = (frame0 * std + mean).clamp(0, 1).cpu()
            T.ToPILImage()(frame0_denorm).save(os.path.join(save_dir, f"lab_{label}_{j}_{vid_id}_frame0.jpg"))
            images = images.unsqueeze(0)
            attn_mask = torch.ones(
                images.size(0), images.size(1), 
                dtype=torch.long,               
                device=device
            )
            images, attn_mask = images.to(device), attn_mask.to(device)
            embedds = model(images, attn_mask)
            print(embedds.shape)
            emb_list[idx].append(embedds[0][0].cpu())

    for idx, index in enumerate(indicies):
        E = torch.stack(emb_list[idx], dim=0)                 # [N, D]
        E = torch.nn.functional.normalize(E, dim=1)
        cos_sim = (E @ E.t()).cpu().numpy()              # [N, N]
        # np.save(os.path.join(args.folder,args.set,f"cosine_similarity_{index}.npy"), cos_sim)
        # print("Cosine similarity (order = epochs + last):\n", cos_sim)

        # embeddings_path = os.path.join(args.folder,args.set, f"embeddings_{index}.npy")
        # np.save(embeddings_path, E.cpu().numpy())
        # print(f"Saved embeddings to: {embeddings_path}")

        plt.figure(figsize=(6, 5))
        plt.imshow(cos_sim, cmap="viridis", interpolation="nearest")
        plt.colorbar()
        plt.title(f"Cosine Similarity - Label {idx}")
        plt.xticks(range(len(emb_list[idx])), [f"epoch_{i}" for i in epochs]+["epoch_last"])
        plt.yticks(range(len(emb_list[idx])), [f"epoch_{i}" for i in epochs]+["epoch_last"])

        # ADD values on the heatmap
        for i in range(len(cos_sim)):
            for j in range(len(cos_sim)):
                plt.text(j, i, f"{cos_sim[i,j]:.2f}",
                        ha="center", va="center", color="white" if cos_sim[i,j] < 0.5 else "black")

        heatmap_path = os.path.join(args.folder, args.set, f"cosine_similarity_{index}.png")
        plt.savefig(heatmap_path, bbox_inches="tight")
        plt.close()
        print(f"Saved cosine similarity heatmap to: {heatmap_path}")

if __name__ == "__main__":
    main()