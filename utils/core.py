from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, confusion_matrix
import torch 
import random
import matplotlib.pyplot as plt
import torch.nn as nn
import os
from pathlib import Path
import numpy as np
import json

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    
    torch.use_deterministic_algorithms(True, warn_only=True)

def plot_and_save_confusion_matrix(cm_norm, save_path, class_names=None, title="Normalized Confusion Matrix"):
    num_classes = len(class_names)
    plt.figure(figsize=(8, 8))
    im = plt.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=14)
    plt.colorbar(im, fraction=0.046, pad=0.04)

    current_num_classes = len(cm_norm[0])
    thresh = cm_norm.max() / 2.0
    for i in range(current_num_classes):
        for j in range(current_num_classes):
            val = cm_norm[i, j]
            plt.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=12, fontweight="bold"
            )

    plt.xticks(np.arange(num_classes), class_names, rotation=45, ha="right", fontsize=11)
    plt.yticks(np.arange(num_classes), class_names, fontsize=11)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.tight_layout()

    plt.savefig(save_path, dpi=200)
    plt.close()

def save_checkpoint(state, is_best: bool, save_dir: str, fold_num:int, exp_name:str,val_metrics,train_metrics, num_classes, epoch):
    save_dir = os.path.join(save_dir,exp_name, f'fold_{fold_num}')
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    name = 'last'
    if epoch is not None:
        name = f'epoch_{epoch}'
    last_path = os.path.join(save_dir, f"{name}.pt")
    best_path = os.path.join(save_dir, "best.pt")
    torch.save(state, last_path)
    if is_best:
        torch.save(state, best_path)

        plot_and_save_confusion_matrix(
            val_metrics["confusion_matrix_norm"],
            save_path=os.path.join(save_dir, "val_confusion_matrix_norm.png"),
            class_names=[str(i) for i in range(num_classes)]
        )
        plot_and_save_confusion_matrix(
            train_metrics["confusion_matrix_norm"],
            save_path=os.path.join(save_dir, "train_confusion_matrix_norm.png"),
            class_names=[str(i) for i in range(num_classes)]
        )

        #  change to list instead of numpy 
        for key in ["confusion_matrix", "confusion_matrix_norm"]:
            if isinstance(val_metrics[key], np.ndarray):
                val_metrics[key] = val_metrics[key].tolist()
            if isinstance(train_metrics[key], np.ndarray):
                train_metrics[key] = train_metrics[key].tolist()

        best_val_metrics_path = os.path.join(save_dir,"best_val_metrics.json")
        with open(best_val_metrics_path, "w") as f:
            json.dump(val_metrics, f, indent=4)
    
        corr_train_metrics_path = os.path.join(save_dir,"corr_train_metrics.json")
        with open(corr_train_metrics_path, "w") as f:
            json.dump(train_metrics, f, indent=4)

    
    return last_path, (best_path if is_best else None)


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_frozen_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if not p.requires_grad)


def _metrics_from_preds(all_labels, all_preds, cfg):
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(cfg["num_classes"])))
    # normalize by row (true class)
    cm_norm = cm.astype(np.float32) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return {
        "balanced_acc": balanced_accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro", zero_division=0),
        "f1_weighted": f1_score(all_labels, all_preds, average="weighted", zero_division=0),
        "confusion_matrix": cm,         
        "confusion_matrix_norm": cm_norm
    }

def save_stats_on_val_train_metrics(best_val_metrics, corresponding_train_metrics, save_dir, exp_name, fold):
     # save the average metrics
    val_metrics_to_avg = list(best_val_metrics.values())
    val_metric_names = val_metrics_to_avg[0].keys()

    val_summary_stats = {}
    val_summary_stats['fold'] = fold
    for metric in val_metric_names:
        if metric in ["confusion_matrix", "confusion_matrix_norm"]:
            continue
        values = [m[metric] for m in val_metrics_to_avg]
        val_summary_stats[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }

    # Save summary to JSON
    val_summary_path = os.path.join(save_dir, exp_name, "final_metrics.json")
    with open(val_summary_path, "w") as f:
        json.dump(val_summary_stats, f, indent=4)

    train_metrics_to_avg = list(corresponding_train_metrics.values())
    train_metrics_names = train_metrics_to_avg[0].keys()
    train_summary_stats = {}
    train_summary_stats['fold'] = fold
    for metric in train_metrics_names:
        if metric in ["confusion_matrix", "confusion_matrix_norm"]:
            continue
        values = [m[metric] for m in train_metrics_to_avg]
        train_summary_stats[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }
    train_summary_path = os.path.join(save_dir, exp_name, "final_metrics_train.json")
    with open(train_summary_path, "w") as f:
        json.dump(train_summary_stats, f, indent=4)

def apply_tgc(image, n_lines=4, sigma_strength=0.05):
    """Simulate Time Gain Compensation"""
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

def add_speckle_noise(tensor, mean=0.0, std=0.1):
    noise = torch.randn_like(tensor) * std
    return tensor + tensor * noise

