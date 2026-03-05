from torch.utils.data import Dataset
import os
import torch
import numpy as np
from PIL import Image
from collections import defaultdict, Counter
from torch.nn.utils.rnn import pad_sequence
import random

from typing import Iterable, List, Sequence, Optional, Dict
import pandas as pd
import torchvision.transforms.v2 as T 
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from torch.utils.data import DataLoader
import cv2

class GroupedVideoDataset(Dataset):
    def __init__(self,root_dir, patients_list, labels_df, max_len, num_classes,transform=None, radon_type=1):
        self.patient_vid_ids_with_labels = []

        for row in labels_df.itertuples(index=False):
            patient_id = '_'.join(row.Patient_Zone_ID.split("_")[:-1])
            if patient_id in patients_list:
                id, label, frames_path = row.Patient_Zone_ID, row.label, row.frames_path
                self.patient_vid_ids_with_labels.append((id, label, frames_path))

        self.root_dir=root_dir
        self.labels = [x for _, x, _ in self.patient_vid_ids_with_labels]
        self.max_len = max_len
        self.transform = transform
        self.data_set_name = os.path.basename(root_dir)
        self.radon_type = radon_type

    def __len__(self):
        return len(self.patient_vid_ids_with_labels)

    def __getitem__(self, idx):

        patient_zone_id, label, frames_path = self.patient_vid_ids_with_labels[idx]
        patient_zone_id_splits =patient_zone_id.split("_")
        frames_folder = os.path.join(self.root_dir, *patient_zone_id_splits)
        frame_paths, chosen_frames = self.get_gaussian_distributed_frames([path for path in os.listdir(frames_folder) if path != 'masks'])

        frames = []
        for path in  frame_paths:
            img = Image.open(os.path.join(frames_folder,path)).convert('RGB')
            frame_number = int(path.split(".")[0].split("_")[-1])
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        frames_tensor = torch.stack(frames)  # (T, C, H, W)

        radon_values =[]
        for i, path in enumerate(frame_paths):
            img_path = os.path.join(frames_folder, path)
            gray = cv2.cvtColor(cv2.resize(cv2.imread(img_path), (224, 224)), cv2.COLOR_BGR2GRAY)
            values_from_function = self.get_radon_values_from_sinogram(os.path.join(frames_folder,path),gray)
            radon_values.append(values_from_function)
        radon_values_tensor=torch.stack(radon_values)
        return frames_tensor, radon_values_tensor, label, patient_zone_id    

    
    def get_gaussian_distributed_frames(self, frame_paths):
        frame_paths = sorted(
            frame_paths,
            key=lambda x: int(x.split(".")[0].split('_')[-1])
        )

        n = len(frame_paths)
        chosen = np.arange(0, n)
        if n > self.max_len:
            indices = np.arange(n)
            center  = (n - 1) / 2
            sigma   = n / 4
            # Gaussian weights centered in the middle
            weights = np.exp(-0.5 * ((indices - center) / sigma) ** 2)
            weights /= weights.sum()
            rng = np.random.default_rng()
            chosen = np.sort(rng.choice(n, self.max_len, replace=False, p=weights))
            frame_paths = [frame_paths[i] for i in chosen]  

        return frame_paths, chosen


    def get_radon_values_from_sinogram(self, path, gray):
        sinogram_path = path.replace('Lung_Database_Frames', 'Radon_Frames')
        a_peaks = get_peaks(sinogram_path=sinogram_path, angle_min=80, angle_max=100, top_k=2, threshold=0.75)
        y_cut_value = get_cut_y_value(a_peaks, gray)
        if self.radon_type == 1:
            b_peaks = get_peaks(sinogram_path=sinogram_path, angle_min=130, angle_max=230, top_k=2, threshold=0.55)
            return get_highest_five_lines(b_peaks, y_cut_value, gray)
        elif self.radon_type == 2:
            intensities = get_mean_line_intensitie_across_angles(sinogram_path, gray,y_cut_value,angle_min=130, angle_max=230)
            return intensities


def get_peaks(sinogram_path, angle_min, angle_max, top_k, threshold):
    S = cv2.imread(sinogram_path, cv2.IMREAD_GRAYSCALE)
    if S is None:
        raise FileNotFoundError(sinogram_path)

    rho_bins, n_angles = S.shape
    theta = np.linspace(0.0, 360.0, n_angles, endpoint=False)

    mask = (theta >= angle_min) & (theta <= angle_max)
    Ssub = S[:, mask]
    thetas = theta[mask]

    peaks = []
    for i, ang in enumerate(thetas):
        col = Ssub[:, i]
        idxs = np.argsort(col)[-top_k:][::-1]
        vals = col[idxs].astype(np.float32) / 255.0
        for r, v in zip(idxs, vals):
            if v >= threshold:
                peaks.append((int(r), float(ang), float(v)))

    return np.array(peaks, np.float32) if peaks else np.empty((0, 3), np.float32)


def get_cut_y_value(peaks, gray, y_bin=5, rho_bins=None):
    h, w = gray.shape[:2]
    cx, cy = w // 2, h // 2
    center = (cx, cy)

    if rho_bins is None:
        rho_bins = h

    bin_data = {}

    for rho, theta_deg, val in peaks:
        theta_deg = 360 - theta_deg
        theta = np.deg2rad(theta_deg)
        a, b = np.cos(theta), np.sin(theta)

        rho_shifted = rho - (rho_bins / 2)
        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]

        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))

        ok, p1c, p2c = cv2.clipLine((0, 0, w, h), pt1, pt2)
        if not ok:
            continue

        mask = np.zeros((h, w), np.uint8)
        cv2.line(mask, p1c, p2c, 255, 1)
        line_pixels = gray[mask == 255]
        mean_int = float(line_pixels.mean()) if line_pixels.size else 0.0

        midy = int((p1c[1] + p2c[1]) / 2)
        bidx = int(midy // y_bin)

        rec = {"midy": midy, "mean": mean_int}
        bin_data.setdefault(bidx, []).append(rec)

    if not bin_data:
        return h // 2

    bins = sorted(bin_data.keys())
    scores, cut_ys = [], []

    for b in bins:
        means = [r["mean"] for r in bin_data[b]]
        mids = [r["midy"] for r in bin_data[b]]
        scores.append(float(np.sum(means)))
        cut_ys.append(int(np.mean(mids)))

    best_i = int(np.argmax(scores))
    return cut_ys[best_i]

def get_mean_line_intensitie_across_angles(sinogram_path, gray,y_cut_value, angle_min, angle_max,):
    S = cv2.imread(sinogram_path, cv2.IMREAD_GRAYSCALE)
    n_angles = S.shape[1]
    theta = np.linspace(0., 360., n_angles, endpoint=False)
    mask = (theta >= angle_min) & (theta <= angle_max)
    Ssub = S[:, mask]
    thetas = theta[mask]

    rho_idx = np.argmax(Ssub, axis=0)   #get the hghest intensity for each angle
    vals    = Ssub[rho_idx, np.arange(Ssub.shape[1])].astype(np.float32) / 255.0 # optional i dont need them now
    peaks = np.stack([rho_idx.astype(np.float32), thetas.astype(np.float32), vals], axis=1)

    h, w = gray.shape[:2]
    center = (w / 2.0, h / 2.0)
    bin_data = {}
    line_intensities_mean = []
    for rho, theta_deg, val in peaks:
        theta_deg_adj = 360.0 - float(theta_deg)
        theta = np.deg2rad(theta_deg_adj)
        a, b = np.cos(theta), np.sin(theta)

        rho_shifted = float(rho) - (h / 2.0)

        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]

        pt1 = (int(round(x0 + 1000 * (-b))), int(round(y0 + 1000 * (a))))
        pt2 = (int(round(x0 - 1000 * (-b))), int(round(y0 - 1000 * (a))))

        # 1px mask along the line
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(mask, pt1, pt2, 255, thickness=1)

        # Keep only pixels at/under the cut line if requested
        if y_cut_value is not None:
            below_mask = np.zeros_like(mask, dtype=np.uint8)
            below_mask[int(y_cut_value):, :] = 1
            mask = (((mask == 255) & (below_mask == 1)) * 255).astype(np.uint8)

        # Mean intensity on that line
        sel = (mask == 255)
        if np.any(sel):
            line_intensity_mean = float(np.mean(gray[sel]))
        else:
            line_intensity_mean = float(0)  # no pixels intersected
        line_intensities_mean.append(line_intensity_mean)
    
    line_intensities_mean = torch.tensor(line_intensities_mean, dtype=torch.float32)
    eps = 1e-6
    mu = line_intensities_mean.mean()
    sigma = line_intensities_mean.std(unbiased=False).clamp_min(eps)
    line_intensities_mean = (line_intensities_mean - mu) / sigma

    return line_intensities_mean


def _fixed_len_tensor(vals: List[float], length: int, fill: float = 0) -> torch.Tensor:
    """Pad or truncate a list to a fixed length and return a float32 tensor. if i get less than 5 max lines i return 0s instead"""
    if len(vals) < length:
        vals = vals + [fill] * (length - len(vals))
    else:
        vals = vals[:length]
    return torch.tensor(vals, dtype=torch.float32)

def get_highest_five_lines(b_peaks, y_cut_value, gray, max_lines=5, bin_deg=5):
    bin_data = {}
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    for rho, theta_deg, val in b_peaks:
        theta_deg = 360-theta_deg
        theta = np.deg2rad(theta_deg)
        a, b = np.cos(theta), np.sin(theta)
        rho_shifted = rho - (h / 2)

        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
        
        # calculate mean intensity across that line.
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(mask, pt1, pt2, 255, thickness=1)

        below_mask = np.zeros_like(mask, dtype=np.uint8)
        below_mask[y_cut_value:, :] = 1
        mask = (((mask == 255) & (below_mask == 1)) * 255).astype(np.uint8)
        
        # line_intensity_mean = np.mean(gray[mask == 255])
        if np.any(mask == 255):
            line_intensity_mean = np.mean(gray[mask == 255])
        else:
            line_intensity_mean = 0.0
        theta_mod = theta_deg % 180.0
        bin_idx = int(theta_mod // bin_deg)
        bin_data.setdefault(bin_idx, []).append((line_intensity_mean, theta_deg, rho_shifted))

    if not bin_data:
        return _fixed_len_tensor([0] * (2 * max_lines), 2 * max_lines)

    # compute mean intensity per bin, keep best line in that bin
    bin_results = []
    for bin_idx, vals in bin_data.items():
        mean_val = np.mean([v[0] for v in vals])  # average intensity in this bin
        best_line_intensity, best_theta, rho_shifted = max(vals, key=lambda x: x[0])  # highest-intensity line in this bin
        # convert back to orig value
        best_theta = 360 - best_theta
        bin_results.append((mean_val, best_theta, rho_shifted))

    bin_results.sort(key=lambda x: x[0], reverse=True)
    return_intensity = []
    return_degree = []
    return_rho_shifted = []
    for i, (mean_val, best_theta, rho_shifted) in enumerate(bin_results[:max_lines]):
        return_intensity.append(mean_val)
        return_degree.append(best_theta)
        return_rho_shifted.append(rho_shifted)


    return_rho_shifted = _fixed_len_tensor(return_rho_shifted, max_lines)
    
    return_intensity = _fixed_len_tensor(return_intensity, max_lines)
    eps = 1e-6
    mu = return_intensity.mean()
    sigma = return_intensity.std(unbiased=False).clamp_min(eps)
    return_intensity = (return_intensity - mu) / sigma


    return_degree = _fixed_len_tensor(return_degree, max_lines, fill = 180)
    return_degree = (return_degree - 130) / (230 - 130)

    
    # return torch.cat((return_intensity, return_degree, return_rho_shifted), dim=0)
    return torch.cat((return_intensity, return_degree), dim=0)


def collate_videos(batch):
    videos, radon_values, labels, ids = zip(*batch)  # lists/tuples
    lengths = torch.tensor([v.size(0) for v in videos], dtype=torch.long)
    # pad along time (dim=0) and put batch first
    videos_padded = pad_sequence(videos, batch_first=True)  # (B, T_max, C, H, W)
    T_max = videos_padded.size(1)

    # attention mask: 1 for real frames, 0 for padded
    attn_mask = torch.arange(T_max).unsqueeze(0) < lengths.unsqueeze(1)  # (B,T_max)
    attn_mask = attn_mask.to(torch.bool)

    labels = torch.tensor(labels, dtype=torch.long)
    radon_values_padded =  pad_sequence(radon_values, batch_first=True)
    return videos_padded, lengths, labels, attn_mask, list(ids), radon_values_padded