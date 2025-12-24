# simple_tsne_and_similarity_separate.py
import os, numpy as np, matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

# ========= PATHS (edit these) =========
EXP_DIR = "/l/users/alya.almsouti/checkpoints/2_fold_transformer_hico_unfrozen_adamw_20251103_143131/fold_1/tsne"
TRAIN_FRAMES = os.path.join(EXP_DIR, "embeddings_train_frames.npz")
VAL_FRAMES   = os.path.join(EXP_DIR, "embeddings_val_frames.npz")
TRAIN_VID    = os.path.join(EXP_DIR, "embeddings_train_video.npz")
VAL_VID      = os.path.join(EXP_DIR, "embeddings_val_video.npz")
OUT_DIR = os.path.join(os.path.dirname(EXP_DIR), "tsne_simple_out")
os.makedirs(OUT_DIR, exist_ok=True)
SEED = 42
np.random.seed(SEED)

# ========= HELPERS =========
def load_npz(path):
    d = np.load(path)
    return d["X"], d["y"]

def nonzero_mask(frames_2d):
    return ~np.all(frames_2d == 0, axis=1)

def run_tsne(x):
    if x.shape[0] == 0: return np.empty((0,2))
    perplexity = max(5, min(30, x.shape[0] // 50))
    return TSNE(n_components=2, init="pca", perplexity=perplexity, random_state=SEED).fit_transform(x)

def scatter_tsne(Z, y, title, savepath):
    plt.figure(figsize=(7,7))
    for c in np.unique(y):
        m = (y == c)
        plt.scatter(Z[m,0], Z[m,1], s=10, alpha=0.85, label=str(int(c)))
    plt.title(title); plt.legend(markerscale=2, fontsize=8)
    plt.tight_layout(); plt.savefig(savepath, dpi=200); plt.close()

def norm_rows(X):
    n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X / n

# ========= LOAD =========
F_tr, yF_tr = load_npz(TRAIN_FRAMES)
F_va, yF_va = load_npz(VAL_FRAMES)
V_tr, yV_tr = load_npz(TRAIN_VID)
V_va, yV_va = load_npz(VAL_VID)

# ========= 1) One random non-zero frame per video (train & val separately) =========
def one_random_frame_per_video(F, yF):
    N, T, D = F.shape
    frames, labels = [], []
    for i in range(N):
        m = nonzero_mask(F[i])
        idxs = np.flatnonzero(m)
        if idxs.size == 0: continue
        t = np.random.choice(idxs)
        frames.append(F[i, t])
        labels.append(int(yF[i, t]) if yF.ndim == 2 else int(yF[i]))
    if not frames:
        return np.empty((0, D)), np.empty((0,), dtype=int)
    return np.stack(frames, axis=0), np.array(labels, dtype=int)

# --- Train ---
oneF_tr, lab_tr = one_random_frame_per_video(F_tr, yF_tr)
Z_tr = run_tsne(oneF_tr)
scatter_tsne(Z_tr, lab_tr, "t-SNE: One Random Non-zero Frame per Video (train)",
             os.path.join(OUT_DIR, "tsne_one_frame_train.png"))

# --- Val ---
oneF_va, lab_va = one_random_frame_per_video(F_va, yF_va)
Z_va = run_tsne(oneF_va)
scatter_tsne(Z_va, lab_va, "t-SNE: One Random Non-zero Frame per Video (val)",
             os.path.join(OUT_DIR, "tsne_one_frame_val.png"))

# ========= 2) TSNE on ALL non-zero frames (train & val separately) =========
def collect_all_nonzero(F, yF, max_points=None):
    N, T, D = F.shape
    m = ~np.all(F == 0, axis=2)
    idx = np.argwhere(m)
    if idx.size == 0:
        return np.empty((0, D)), np.empty((0,), dtype=int)
    if max_points and idx.shape[0] > max_points:
        idx = idx[np.random.choice(idx.shape[0], size=max_points, replace=False)]
    frames = F[idx[:,0], idx[:,1]]
    labels = yF[idx[:,0], idx[:,1]] if yF.ndim == 2 else yF[idx[:,0]]
    return frames, labels.astype(int)

MAX_POINTS = 20000  # limit for large datasets

# --- Train ---
allF_tr, allY_tr = collect_all_nonzero(F_tr, yF_tr, max_points=MAX_POINTS)
Z_tr_all = run_tsne(allF_tr)
scatter_tsne(Z_tr_all, allY_tr, "t-SNE: All Non-zero Frames (train)",
             os.path.join(OUT_DIR, "tsne_all_frames_train.png"))

# --- Val ---
allF_va, allY_va = collect_all_nonzero(F_va, yF_va, max_points=MAX_POINTS)
Z_va_all = run_tsne(allF_va)
scatter_tsne(Z_va_all, allY_va, "t-SNE: All Non-zero Frames (val)",
             os.path.join(OUT_DIR, "tsne_all_frames_val.png"))

# ========= 3) Similarity plots for 4 random videos =========
def plot_similarities(F, V, split_name, out_prefix, num_videos=4):
    N, T, Df = F.shape
    vids = [i for i in range(N) if nonzero_mask(F[i]).any()]
    if not vids: return
    vids = np.random.choice(vids, size=min(num_videos, len(vids)), replace=False)

    for i in vids:
        frames = F[i]
        m = nonzero_mask(frames)
        frames_nz = frames[m]
        if frames_nz.shape[0] == 0: continue
        frames_nz = norm_rows(frames_nz)
        vid = norm_rows(V[i:i+1])

        if frames_nz.shape[1] == vid.shape[1]:
            s = frames_nz @ vid[0]
            plt.figure(figsize=(7,3.2))
            plt.plot(s, marker='.', linewidth=1)
            plt.title(f"{split_name} vid {i}: Cosine(frame, video)")
            plt.xlabel("frame idx"); plt.ylabel("cosine")
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{out_prefix}_vid{i}_frame_vs_video.png"), dpi=200)
            plt.close()

        S = cosine_similarity(frames_nz)
        plt.figure(figsize=(5.5,4.8))
        plt.imshow(S, aspect='auto', interpolation='nearest')
        plt.title(f"{split_name} vid {i}: Frame-Frame Cosine")
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{out_prefix}_vid{i}_frame_frame_heatmap.png"), dpi=200)
        plt.close()

plot_similarities(F_tr, V_tr, "train", "sim_train", num_videos=4)
plot_similarities(F_va, V_va, "val",   "sim_val",   num_videos=4)

print("✅ Done. Plots saved to:", OUT_DIR)
