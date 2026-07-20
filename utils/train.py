import torch 
import random
import torch.nn as nn
import os
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from video_datasets.dataset import collate_videos, FixedMixStratifiedBatchSampler
import torch.optim as optim
from utils.core import _metrics_from_preds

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
    bb_params = list(model.encoder.parameters())
    rest_params = [p for n, p in model.named_parameters() if not n.startswith("encoder")]

    # if cfg['backbone_learning_rate'] >= 1.0:
    # else:
    #     backbone_lr = cfg["backbone_learning_rate"]
    backbone_lr = 0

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
