import math
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def denorm_imagenet(x_chw: torch.Tensor) -> np.ndarray:
    x = x_chw.detach().cpu().permute(1, 2, 0).numpy()
    x = x * np.array(IMAGENET_DEFAULT_STD) + np.array(IMAGENET_DEFAULT_MEAN)
    return np.clip(x, 0, 1)


def overlay_attention(image_hwc, attn_map_2d, alpha=0.5, cmap="inferno", vmin=None, vmax=None):
    H, W, _ = image_hwc.shape
    m = cv2.resize(attn_map_2d, (W, H))
    if vmin is None:
        vmin = float(np.min(m))
    if vmax is None:
        vmax = float(np.max(m))
    m = (m - vmin) / (vmax - vmin + 1e-6)
    heat = plt.get_cmap(cmap)(m)[..., :3]
    return np.clip((1 - alpha) * image_hwc + alpha * heat, 0, 1)


def plot_overlay(ax, image_hwc, vec_1d, img_size, patch_size, title, cmap="inferno", vmin=None, vmax=None):
    grid = img_size // patch_size
    m = vec_1d.reshape(grid, grid)
    ax.imshow(overlay_attention(image_hwc, m, alpha=0.5, cmap=cmap, vmin=vmin, vmax=vmax))
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    norm = mpl.colors.Normalize(
        vmin=vmin if vmin is not None else float(np.min(m)),
        vmax=vmax if vmax is not None else float(np.max(m)),
    )
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm


def plot_grid_over_layers(vecs, title_prefix, out_path, orig, img_size, patch_size, cmap="inferno"):
    L = len(vecs)
    ncols = 6
    nrows = math.ceil(L / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3 * ncols, 3 * nrows))
    axes = np.array(axes).reshape(-1)

    sm = None
    for i in range(L):
        sm = plot_overlay(
            axes[i],
            orig,
            vecs[i],
            img_size=img_size,
            patch_size=patch_size,
            title=f"{title_prefix} {i}",
            cmap=cmap,
        )
    for j in range(L, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"{title_prefix} overlays", fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.85, 0.95])
    if sm is not None:
        fig.colorbar(sm, ax=axes[:L], fraction=0.02, pad=0.01)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def enable_attn_capture(vit):
    for blk in vit.blocks:
        attn = blk.attn

        def fwd(self, x):
            B, N, C = x.shape
            qkv = (
                self.qkv(x)
                .reshape(B, N, 3, self.num_heads, C // self.num_heads)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv
            A = (q @ k.transpose(-2, -1)) * self.scale
            A = A.softmax(dim=-1)
            self.last_attn = A.detach()  # (B,H,N,N)
            x = (A @ v).transpose(1, 2).reshape(B, N, C)
            x = self.proj(x)
            x = self.proj_drop(x)
            return x

        attn.forward = fwd.__get__(attn, attn.__class__)


def attention_rollout(attentions):
    # attentions: list of (B,H,N,N)
    B, H, N, _ = attentions[0].shape
    device = attentions[0].device
    R = torch.eye(N, device=device).unsqueeze(0).repeat(B, 1, 1)
    for A in attentions:
        A = A.mean(dim=1)  # (B,N,N)
        A = 0.5 * A + 0.5 * torch.eye(N, device=device)
        A = A / (A.sum(dim=-1, keepdim=True) + 1e-6)
        R = A @ R
    return R


def get_cls_to_patch_attn_per_layer(vit) -> list[np.ndarray]:
    out = []
    for blk in vit.blocks:
        A = blk.attn.last_attn      # (B,H,N,N)
        A = A[0].mean(dim=0)        # (N,N)
        out.append(A[0, 1:].detach().cpu().numpy())  # (Np,)
    return out


def get_cls_to_patch_cosim_per_layer(embeddings_through_blocks) -> list[np.ndarray]:
    out = []
    for emb in embeddings_through_blocks:
        x = emb[0]  # (1+Np, D)
        cls = x[0]
        pt = x[1:]
        cls = cls / (cls.norm() + 1e-6)
        pt = pt / (pt.norm(dim=-1, keepdim=True) + 1e-6)
        sims = (pt @ cls).detach().cpu().numpy()  # (Np,)
        out.append(sims)
    return out