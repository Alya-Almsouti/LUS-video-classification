import os
import json
import argparse

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torchvision.transforms.v2 as T

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.train import configure_mask_df
from video_datasets.dataset import GroupedVideoDataset, collate_videos
from models.autoencoder_downstream import DAE_Downstream
from models.model_baseline import Baseline
from utils.vis_helpers import enable_attn_capture


@torch.no_grad()
def mask_to_center_token_batch(masks: torch.Tensor, patch: int) -> torch.Tensor:
    B, H, W = masks.shape
    m = masks.float()
    s = m.flatten(1).sum(dim=1)

    ys = torch.arange(H, device=masks.device).float()
    xs = torch.arange(W, device=masks.device).float()

    cy = (m.sum(dim=2) * ys[None, :]).sum(dim=1) / (s + 1e-8)
    cx = (m.sum(dim=1) * xs[None, :]).sum(dim=1) / (s + 1e-8)

    empty = (s <= 0)
    if empty.any():
        cy[empty] = (H - 1) / 2.0
        cx[empty] = (W - 1) / 2.0

    gh, gw = H // patch, W // patch
    py = torch.clamp((cy / patch).long(), 0, gh - 1)
    px = torch.clamp((cx / patch).long(), 0, gw - 1)

    return 1 + py * gw + px


@torch.no_grad()
def build_token_distance_matrix(H: int, W: int, patch: int, device) -> torch.Tensor:
    gh, gw = H // patch, W // patch
    ys = (torch.arange(gh, device=device).float() + 0.5) * patch
    xs = (torch.arange(gw, device=device).float() + 0.5) * patch
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (196,2)
    d = torch.cdist(coords, coords)  # (196,196)
    D = torch.zeros((1 + d.shape[0], 1 + d.shape[1]), device=device)
    D[1:, 1:] = d
    return D  # (197,197)


import matplotlib.cm as cm

def plot_block_head_distances(mean_dist, std_dist, block_ids, title, save_path,
                              sort_heads=True, alpha_fill=0.12):

    mean_dist = np.asarray(mean_dist)
    std_dist = np.asarray(std_dist)
    B, H = mean_dist.shape

    if block_ids is None:
        block_ids = list(range(B))

    plt.figure(figsize=(8, 5), dpi=150)

    # Generate N distinct colors
    cmap = cm.get_cmap("tab20", len(block_ids))  # supports up to 20 distinct colors

    for i, b in enumerate(block_ids):
        color = cmap(i)

        y = mean_dist[b].copy()
        s = std_dist[b].copy()

        if sort_heads:
            order = np.argsort(y)
            y, s = y[order], s[order]
            x = np.arange(H)
        else:
            x = np.arange(H)

        plt.plot(x, y, marker="o", linewidth=2, markersize=4,
                 label=f"encoder block {b+1}", color=color)


        plt.fill_between(x, y - s, y + s,
                         alpha=alpha_fill, color=color)

    plt.xlabel("Attention Head" if sort_heads else "Attention Head")
    plt.ylabel("Mean Distance (in pixels)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend(
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),  # move outside right
        borderaxespad=0.0
    )
    plt.tight_layout()
    plt.savefig(save_path)


@torch.no_grad()
def collect_cls_and_all(model, loader, patch: int, device: str, baseline:bool = False):
    """
    Computes BOTH metrics in one pass over data:
      - CLS metric:   E[d] = sum_j Attn(CLS->j) * D[q, j]   (skips empty-mask frames)
      - ALL metric:   E[d] = sum_j Attn(q->j)   * D[q, j]   (uses q for every frame; empty mask -> q = center)
    """
    model.eval()
    if baseline:
        vit = model.image_encoder
    else:
        vit = model.encoder
    nb = len(vit.blocks)
    nh = getattr(vit.blocks[0].attn, "num_heads", None) or vit.blocks[0].attn.m.num_heads

    # CLS accumulators (per valid frame)
    cls_sum = torch.zeros((nb, nh), device=device)
    cls_sum2 = torch.zeros((nb, nh), device=device)
    cls_count = torch.zeros((nb, nh), device=device)

    # ALL accumulators (per batch mean over (B,T), then average over batches) — matches your original style
    all_sum = torch.zeros((nb, nh), device=device)
    all_sum2 = torch.zeros((nb, nh), device=device)
    n_batches = 0

    for batch in tqdm(loader, desc="collect(cls+all)", total=len(loader)):
        images = batch[0].to(device, non_blocking=True)   # (B,T,3,H,W)
        attn_mask = batch[3].to(device, non_blocking=True)
        masks = batch[5].to(device, non_blocking=True)

        B, T, _, H, W = images.shape
        masks2d = masks[:, :, 0] if masks.dim() == 5 else masks  # (B,T,H,W)
        D = build_token_distance_matrix(H, W, patch, device=device)

        masks_flat = masks2d.reshape(B * T, H, W)
        valid = (masks_flat.flatten(1).sum(dim=1) > 0)            # (B*T,)

        q_all = mask_to_center_token_batch(masks_flat, patch)     # (B*T,) with empty->image center
        q_all_bt = q_all.view(B, T)                               # (B,T)

        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(1)
        q_cls = q_all[valid]                                      # (Nv,)

        _ = model(images, attn_mask)  # fills last_attn for all blocks

        for b in range(nb):
            attn = vit.blocks[b].attn.last_attn
            if attn.dim() == 4:
                attn_bt = attn.view(B, T, attn.shape[1], 197, 197)          # (B,T,nh,197,197)
                attn_flat = attn                                           # (B*T,nh,197,197)
            elif attn.dim() == 5:
                attn_bt = attn                                              # (B,T,nh,197,197)
                attn_flat = attn.reshape(B * T, attn.shape[2], 197, 197)    # (B*T,nh,197,197)
            else:
                raise RuntimeError(f"Unexpected attn shape: {attn.shape}")

            # ---- ALL metric (q -> j) for every frame ----
            btB = torch.arange(B, device=device)[:, None]
            btT = torch.arange(T, device=device)[None, :]
            a_q = attn_bt[btB, btT, :, q_all_bt, :]                          # (B,T,nh,197)
            d_q = D[q_all, :].view(B, T, 197)                                # (B,T,197)
            exp_all = (a_q * d_q[:, :, None, :]).sum(dim=-1)                 # (B,T,nh)

            exp_mean = exp_all.mean(dim=(0, 1))
            exp_sq_mean = (exp_all * exp_all).mean(dim=(0, 1))
            all_sum[b] += exp_mean
            all_sum2[b] += exp_sq_mean

            # ---- CLS metric (CLS -> j) only for valid frames ----
            if v_idx.numel() > 0:
                attn_v = attn_flat[v_idx]                                    # (Nv,nh,197,197)
                a_cls = attn_v[:, :, 0, :]                                   # (Nv,nh,197)
                d_ref = D[q_cls, :]                                          # (Nv,197)
                exp_cls = (a_cls * d_ref[:, None, :]).sum(dim=-1)            # (Nv,nh)

                cls_sum[b] += exp_cls.sum(dim=0)
                cls_sum2[b] += (exp_cls * exp_cls).sum(dim=0)
                cls_count[b] += exp_cls.shape[0]

        n_batches += 1

    # finalize ALL
    all_mean = all_sum / max(n_batches, 1)
    all_var = (all_sum2 / max(n_batches, 1)) - all_mean * all_mean
    all_std = torch.sqrt(torch.clamp(all_var, min=0.0))

    # finalize CLS
    denom = torch.clamp(cls_count, min=1.0)
    cls_mean = cls_sum / denom
    cls_var = (cls_sum2 / denom) - cls_mean * cls_mean
    cls_std = torch.sqrt(torch.clamp(cls_var, min=0.0))

    return (
        cls_mean.detach().cpu().numpy(),
        cls_std.detach().cpu().numpy(),
        all_mean.detach().cpu().numpy(),
        all_std.detach().cpu().numpy(),
    )


def load_cfg(exp_dir: str) -> dict:
    with open(os.path.join(exp_dir, "config.json"), "r") as f:
        return json.load(f)


def make_tfms(img_size: int):
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
            T.ToTensor(),
            T.Normalize(
                mean=torch.tensor(IMAGENET_DEFAULT_MEAN),
                std=torch.tensor(IMAGENET_DEFAULT_STD),
            ),
        ]
    )


def build_loader(cfg: dict, split: str, fold: int, batch_size: int, num_workers: int):
    frames_root = cfg["frames_root"]
    splits_dir = cfg["splits_dir"]
    mask_csv = cfg.get('mask_paths_csv_path', '/l/users/alya.almsouti/lungus_dataset/masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv')

    splits_df = pd.read_csv(os.path.join(splits_dir, "splits.csv"))
    labels_df = pd.read_csv(os.path.join(splits_dir, "data_patient_zone_with_labels.csv"))
    mask_paths_df = configure_mask_df(
        {"mask_paths_csv_path": mask_csv, "frames_root": frames_root, "splits_dir": splits_dir}
    )

    ids = (
        splits_df[splits_df["split"] == fold]["Patient_ID"].tolist()
        if split == "val"
        else splits_df[splits_df["split"] != fold]["Patient_ID"].tolist()
    )

    ds = GroupedVideoDataset(
        frames_root,
        ids,
        labels_df,
        cfg["max_len"],
        cfg["num_classes"],
        transform=make_tfms(cfg["img_size"]),
        masks=True,
        masks_df=mask_paths_df,
    )

    shuffle = (split == "train")
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_videos,
        pin_memory=True,
        drop_last=False,
    )


def build_model(cfg: dict, exp_dir: str, fold: int, device: str, baseline: bool = False):
    ckpt = os.path.join(exp_dir, f"fold_{fold}", "best.pt")
    if baseline:
        model = Baseline(num_classes=cfg['num_classes'],
                         backbone=cfg['backbone'],
                         video_aggregator=cfg['video_aggregator'],
                         hierarchical=cfg['hierarchical'])
    else:
        model = DAE_Downstream(
            encoder_model_cfg=cfg["model_cfg"],
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            img_size=cfg["img_size"],
            freeze_backbone=cfg["freeze_backbone"],
            patch_agg=cfg["patch_aggregation"],
        )
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state"], strict=True)
    model = model.to(device).eval()
    if baseline:
        enable_attn_capture(model.image_encoder)
    else:
        enable_attn_capture(model.encoder)
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", required=True, type=str)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--split", default="val", choices=["val", "train"])
    p.add_argument("--fold", default=0, type=int)
    p.add_argument("--batch_size", default=2, type=int)
    p.add_argument("--num_workers", default=2, type=int)
    p.add_argument("--device", default="cuda", type=str)
    p.add_argument("--patch", default=16, type=int)
    p.add_argument("--blocks", default="0,1,2,3,4,5,6,7,8,9,10,11", type=str,
                   help="comma-separated block ids; empty => all blocks")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_cfg(args.exp_dir)
    loader = build_loader(cfg, args.split, args.fold, args.batch_size, args.num_workers)
    model = build_model(cfg, args.exp_dir, args.fold, args.device, args.baseline)

    blocks = None if not args.blocks.strip() else [int(x) for x in args.blocks.split(",")]

    cls_mean, cls_std, all_mean, all_std = collect_cls_and_all(model, loader, args.patch, args.device, args.baseline)

    out_cls = os.path.join(args.exp_dir, f"attn_dist_{args.split}_cls.png")
    out_all = os.path.join(args.exp_dir, f"attn_dist_{args.split}_all.png")

    plot_block_head_distances(cls_mean, cls_std, blocks, "CLS Expected Distance", out_cls)
    plot_block_head_distances(all_mean, all_std, blocks, "Mask-center Query Expected Distance", out_all)
    out_file = os.path.join(args.exp_dir, f"attn_dist_{args.split}_values.npz")

    np.savez(
        out_file,
        cls_mean=cls_mean,
        cls_std=cls_std,
        all_mean=all_mean,
        all_std=all_std,
        blocks=np.array(blocks) if blocks is not None else np.array([])
    )

    print(f"Saved attention distance values to {out_file}")

if __name__ == "__main__":
    main()