# extract_tsne_per_fold.py
import os, re, json, numpy as np
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm
# --- your modules ---
from datasets.dataset import GroupedVideoDataset, collate_videos
from models.model_vit import HicoTransfromer
from models.model_vit_radon import HicoTransfromerRadon
from models.model import Hico1DCNN
from matplotlib.lines import Line2D
from matplotlib import cm
# ====== CONFIG / PATHS ======
EXP_DIR = "/home/alyaalmsouti/VideoWise/checkpoints/46.5_fold_transformer_hico_frozen_20251217_121640" 
cfg = json.load(open(os.path.join(EXP_DIR, "config.json")))
device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

# ====== TRANSFORMS ======
def add_speckle_noise(tensor, mean=0.0, std=0.1):
    noise = torch.randn_like(tensor) * std
    return tensor + tensor * noise

def apply_tgc(image, n_lines=4, sigma_strength=0.05):
    h, w = image.shape[1], image.shape[2]
    y = torch.arange(0, h).float().unsqueeze(1).repeat(1, w)
    tgc_filter = torch.zeros_like(y)
    sigma = h / (n_lines - 1)
    for i in range(n_lines):
        darkness = abs(torch.randn(1).item() * sigma_strength)
        mu = i * sigma
        tgc_filter += torch.exp(-((y - mu) ** 2) / (2 * (sigma / 2) ** 2)) * darkness
    tgc_filter = tgc_filter.unsqueeze(0).expand_as(image)
    return image + tgc_filter

train_tf = T.Compose([
    T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
    T.Resize((cfg['img_size'], cfg['img_size']), interpolation=str_to_pil_interp('bicubic')),
    T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.3, 1.0))], p=0.8),
    T.RandomHorizontalFlip(0.5),
    T.RandomApply([T.RandomRotation(degrees=75)], p=0.8),
    T.RandomApply([T.ColorJitter(brightness=0.2, contrast=(0.9, 1.1))], p=0.5),
    T.RandomAdjustSharpness(sharpness_factor=1.5, p=0.8),
    T.ToTensor(),
    T.Lambda(lambda x: add_speckle_noise(x) if np.random.rand() < 0.8 else x),
    T.Lambda(lambda x: apply_tgc(x)        if np.random.rand() < 0.5 else x),
    T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
])

val_tf = T.Compose([
    T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
    T.Resize((cfg['img_size'], cfg['img_size']), interpolation=str_to_pil_interp('bicubic')),
    T.ToTensor(),
    T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
])

# ====== HELPERS ======
def load_model(cfg):
    if cfg["model"] == "transformer":
        m = HicoTransfromer(
            state_dict_path=cfg["state_dict_path"],
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            freeze_image_encoder=cfg["freeze_backbone"],
            backbone=cfg["backbone"],
            add_new_dropout_layer=cfg["add_new_dropout_layer"],
            p_proj=cfg["p_proj_dropout"],
            p_cat=cfg["p_cat_dropout"],
        )
    elif cfg["model"] == "transformer_with_radon":
        m = HicoTransfromerRadon(
            state_dict_path=cfg["state_dict_path"],
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            nhead=cfg["nhead"],
            num_layers=cfg["num_layers"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            freeze_image_encoder=cfg["freeze_backbone"],
            backbone=cfg["backbone"],
            add_new_dropout_layer=cfg["add_new_dropout_layer"],
            p_proj=cfg["p_proj_dropout"],
            p_cat=cfg["p_cat_dropout"],
            radon_type=cfg["add_radon"],
            use_separate_transformer=cfg["use_separate_transformer"],
        )
    else:
        m = Hico1DCNN(
            embedding_dim=cfg["embedding_dim"],
            num_classes=cfg["num_classes"],
            freeze_image_encoder=cfg["freeze_backbone"],
        )
    return m.to(device).eval()

@torch.no_grad()
def batch_embed_video_and_frames(model, batch, cfg):
    imgs, labels, attn_mask = batch[0].to(device), batch[2].to(device), batch[3].to(device)
    args = (imgs, attn_mask) if not cfg["add_radon"] else (imgs, batch[-1].to(device), attn_mask)

    emb, logits = model(*args, return_embeddings=True)
    vpreds = logits.argmax(dim=1)

    # Shapes from the model:
    # V   : (B, Dv)
    # F   : (B, T, Df)
    # Fpos: (B, T, Df)
    V    = emb["video_embedding"]
    F    = emb["frame_embeddings"]
    Fpos = emb["frame_embeddings_with_positional_encoding"]

    B, T, D = F.shape

    # --- Pad along time dimension to max_T ---
    max_T = 150
    if T < max_T:
        pad_len = max_T - T
        pad_F    = torch.zeros(B, pad_len, D, device=F.device)
        pad_Fpos = torch.zeros(B, pad_len, D, device=Fpos.device)
        F    = torch.cat([F, pad_F], dim=1)
        Fpos = torch.cat([Fpos, pad_Fpos], dim=1)

    # Move everything to CPU / numpy
    V_all    = V.detach().cpu().numpy()                      # (B, Dv)
    yV_all   = labels.detach().cpu().numpy()                 # (B,)
    F_all    = F.detach().cpu().numpy()                      # (B, T, Df)
    Fpos_all = Fpos.detach().cpu().numpy()                   # (B, T, Df)
    VPreds_all = vpreds.detach().cpu().tolist()
    # Repeat labels across time so you can save alongside frames as (B, T)
    T_len  = F_all.shape[1]
    yF_all = np.repeat(yV_all[:, None], T_len, axis=1)       # (B, T)

    return V_all, yV_all, F_all, yF_all, Fpos_all, VPreds_all

def embed_split(loader, model, cfg):
    model.eval()
    V_list, yV_list, F_list, yF_list, Fpos_list, VPreds_list = [], [], [], [], [], []

    for batch in tqdm(loader):
        V_b, yV_b, F_b, yF_b, Fpos_b, VPreds_b = batch_embed_video_and_frames(model, batch, cfg)

        if len(V_b):     V_list.extend(V_b);       yV_list.extend(yV_b)
        if len(F_b):     F_list.extend(F_b);       yF_list.extend(yF_b)
        if len(Fpos_b):  Fpos_list.extend(Fpos_b)
        if len(VPreds_b): VPreds_list.extend(VPreds_b)

    # V    = np.concatenate(V_list,    axis=0) if V_list    else np.empty((0,))
    # yV   = np.concatenate(yV_list,   axis=0) if yV_list   else np.empty((0,), dtype=np.int64)
    # F    = np.concatenate(F_list,    axis=0) if F_list    else np.empty((0,))
    # yF   = np.concatenate(yF_list,   axis=0) if yF_list   else np.empty((0,), dtype=np.int64)
    # Fpos = np.concatenate(Fpos_list, axis=0) if Fpos_list else np.empty((0,))
    V = np.array(V_list)
    yV = np.array(yV_list)
    F = np.array(F_list)
    yF = np.array(yF_list)
    Fpos = np.array(Fpos_list)
    VPreds = np.array(VPreds_list)

    # Final shapes you’ll get now:
    # V   : (N_videos, Dv)
    # yV  : (N_videos,)
    # F   : (N_videos, T, Df)
    # yF  : (N_videos, T)
    # Fpos: (N_videos, T, Df)
    return V, yV, F, yF, Fpos, VPreds


def tsne_videos_and_plot(V, y, out_png, title, max_points=20000):
    if len(V) == 0:
        print(f"[warn] No video embeddings for {title}; skip plot."); return
    if len(V) > max_points:
        idx = np.random.RandomState(42).choice(len(V), size=max_points, replace=False)
        V, y = V[idx], y[idx]
    Z = TSNE(n_components=2, init="pca", perplexity=min(30, max(5, len(V)//50)), random_state=42).fit_transform(V)
    np.savez(out_png.replace(".png", "_coords.npz"), Z=Z, y=y)
    plt.figure(figsize=(6,6))
    for c in np.unique(y):
        m = y == c
        plt.scatter(Z[m,0], Z[m,1], s=10, alpha=0.85, label=str(int(c)))
    plt.title(title); plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout(); plt.savefig(out_png, dpi=200); plt.close()

    from matplotlib import cm

def tsne_videos_and_plot_with_preds(V, y, preds, out_png, title, max_points=20000, perplexity_value=None):
    if len(V) == 0:
        print(f"[warn] No video embeddings for {title}; skip plot."); return

    if len(V) > max_points:
        idx = np.random.RandomState(42).choice(len(V), size=max_points, replace=False)
        V, y, preds = V[idx], y[idx], preds[idx]

    # --- t-SNE projection ---
    if not perplexity_value:
        perplexity_value = min(30, max(5, len(V)//50))
    Z = TSNE(
        n_components=2, init="pca",
        perplexity=perplexity_value, random_state=42
    ).fit_transform(V)

    np.savez(out_png.replace(".png", "_coords.npz"), Z=Z, y=y, preds=preds)

    # --- masks ---
    correct = preds == y
    wrong   = ~correct

    # --- high-contrast colors ---
    bright_colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
    ]
    classes = np.unique(y)
    cmap = {c: bright_colors[i % len(bright_colors)] for i, c in enumerate(classes)}

    plt.figure(figsize=(7, 7))

    # --- correct samples (light tint) ---
    for c in classes:
        m = (y == c) & correct
        if np.any(m):
            plt.scatter(
                Z[m, 0], Z[m, 1],
                s=10, alpha=0.25,
                color=cmap[c]
            )

    # --- misclassified samples (solid color + black edge) ---
    for c in classes:
        m = (y == c) & wrong
        if np.any(m):
            plt.scatter(
                Z[m, 0], Z[m, 1],
                s=25, alpha=0.9,
                color=cmap[c], edgecolors="black", linewidths=0.6, marker="o"
            )

    # --- legends ---
    # 1) marker-style legend (bottom-left)
    style_legend = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', alpha=0.25, label='Correct (light)'),
        Line2D([0], [0], marker='o', color='black', markerfacecolor='gray', alpha=0.9,
               markeredgecolor='black', label='Misclassified (dark w/ edge)')
    ]
    leg1 = plt.legend(handles=style_legend, fontsize=8, loc="lower left", frameon=True)

    # 2) class-color legend (top-right)
    class_legend = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap[c], label=f"Class {int(c)}")
        for c in classes
    ]
    leg2 = plt.legend(handles=class_legend, title="True Classes", fontsize=8,
                      loc="upper right", frameon=True)

    # explicitly add both legends to the axes
    ax = plt.gca()
    ax.add_artist(leg1)
    ax.add_artist(leg2)

    plt.title(title)
    plt.tight_layout()
    splits = out_png.split('.')
    out_png='.'.join([splits[0]+'_'+perplexity_value, splits[1]])
    plt.savefig(out_png, dpi=200)
    plt.close()


def make_loaders_for_fold(fold, cfg):
    import pandas as pd
    csv_file = pd.read_csv(os.path.join(cfg["splits_dir"], "splits.csv"))
    labels_df = pd.read_csv(os.path.join(cfg["splits_dir"], "data_patient_zone_with_labels.csv"))
    train_ids = csv_file[csv_file["split"] != fold]["Patient_ID"].tolist()
    val_ids   = csv_file[csv_file["split"] == fold]["Patient_ID"].tolist()
    # train_ids = train_ids[:1]
    # val_ids = val_ids[:1]
    train_set = GroupedVideoDataset(cfg["frames_root"], train_ids, labels_df, cfg["max_len"], cfg["num_classes"], cfg["add_radon"], transform=train_tf)
    val_set   = GroupedVideoDataset(cfg["frames_root"], val_ids,   labels_df, cfg["max_len"], cfg["num_classes"], cfg["add_radon"], transform=val_tf)
    print(len(train_set), len(val_set))
    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], collate_fn=collate_videos, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=cfg["batch_size"], shuffle=False, num_workers=cfg["num_workers"], collate_fn=collate_videos, pin_memory=True)
    return train_loader, val_loader

# ====== MAIN ======
def main():
    fold_dirs = sorted([d for d in os.listdir(EXP_DIR) if re.match(r"^fold_\d+$", d)], key=lambda x: int(x.split("_")[1]))
    for d in fold_dirs:
        fold = int(d.split("_")[1])
        fold_path, ckpt_path = os.path.join(EXP_DIR, d), os.path.join(EXP_DIR, d, "best.pt")
        out_dir = f"{fold_path}/tsne_best"
        os.makedirs(out_dir, exist_ok=True)
        if not os.path.exists(ckpt_path):
            print(f"[skip] {d}: best.pt not found"); continue

        print(f"[fold {fold}] loading model + data...")
        model = load_model(cfg)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state"], strict=False)
        train_loader, val_loader = make_loaders_for_fold(fold, cfg)


        # ---- VAL ----
        print(f"[fold {fold}] embeddings (val)...")
        if os.path.exists(os.path.join(out_dir, "embeddings_val_video.npz")):
            data = np.load(os.path.join(out_dir, "embeddings_val_video.npz"))
            V_va, yV_va,V_preds_va = data["X"], data["y"], data["preds"]
            tsne_videos_and_plot_with_preds(V_va, yV_va,V_preds_va, os.path.join(out_dir, "tsne_val_videos.png"), f"t-SNE Val Videos (fold {fold})", perplexity_value=40)
        else:
            V_va, yV_va, F_va, yF_va, Fz_va, V_preds_va = embed_split(val_loader, model, cfg)
            print("len(V_va)", len(V_va))
            np.savez(os.path.join(out_dir, "embeddings_val_video.npz"), X=V_va, y=yV_va, preds=V_preds_va)
            np.savez(os.path.join(out_dir, "embeddings_val_frames.npz"), X=F_va, y=yF_va)
            np.savez(os.path.join(out_dir, "embeddings_val_frames_with_positional_encoding.npz"), X=Fz_va, y=yF_va)
            tsne_videos_and_plot_with_preds(V_va, yV_va,V_preds_va, os.path.join(out_dir, "tsne_val_videos.png"), f"t-SNE Val Videos (fold {fold})")
            print(f"  val:   videos {V_va.shape}, frames {F_va.shape}")

        # ---- TRAIN ----
        print(f"[fold {fold}] embeddings (train)...")
        if os.path.exists(os.path.join(out_dir, "embeddings_train_video.npz")):
            data = np.load(os.path.join(out_dir, "embeddings_train_video.npz"))
            V_tr, yV_tr,V_preds_tr = data["X"], data["y"], data["preds"]
            tsne_videos_and_plot_with_preds(V_tr, yV_tr,V_preds_tr, os.path.join(out_dir, "tsne_train_videos.png"), f"t-SNE Train Videos (fold {fold})", perplexity_value = 40)
        else:
            V_tr, yV_tr, F_tr, yF_tr, Fz_tr, V_preds_tr = embed_split(train_loader, model, cfg)
            np.savez(os.path.join(out_dir, "embeddings_train_video.npz"), X=V_tr, y=yV_tr, preds=V_preds_va)
            np.savez(os.path.join(out_dir, "embeddings_train_frames.npz"), X=F_tr, y=yF_tr)
            np.savez(os.path.join(out_dir, "embeddings_train_frames_with_positional_encoding.npz"), X=Fz_tr, y=yF_tr)
            tsne_videos_and_plot_with_preds(V_tr, yV_tr,V_preds_tr, os.path.join(out_dir, "tsne_train_videos.png"), f"t-SNE Train Videos (fold {fold})")
            print(f"  train: videos {V_tr.shape}, frames {F_tr.shape}")

        print(f"[fold {fold}] done")

if __name__ == "__main__":
    main()