from torch.utils.data import Dataset
import os
import torch
import numpy as np
from PIL import Image
import cv2
import pickle
from collections import defaultdict, Counter
from torch.nn.utils.rnn import pad_sequence
import random

from sklearn.model_selection import StratifiedKFold
from typing import Iterable, List, Sequence, Optional, Dict
import pandas as pd
from torchvision import transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from torch.utils.data import DataLoader
import math
class GroupedVideoDataset(Dataset):
    def __init__(self,root_dir, patinets_list, labels_df, max_len=25, num_classes=5,radon_type=0,transform=None, get_frames_chosen = False):
        self.patient_vid_ids_with_labels = []
        for row in labels_df.itertuples(index=False):
            if row.Patient_Zone_ID.split("_")[0] in patinets_list:
                id, label = row.Patient_Zone_ID, row.label
                if num_classes == 3:
                    #  to make them from 0 to 2 instead of 1 to 3
                    label -= 1
                self.patient_vid_ids_with_labels.append((id, label))
        # print('REMOVE me!')
        # self.patient_vid_ids_with_labels = self.patient_vid_ids_with_labels[:100]
        self.root_dir=root_dir
        self.labels = [x for _, x in self.patient_vid_ids_with_labels]
        self.max_len = max_len
        self.radon_type = radon_type
        self.transform = transform
        self.data_set_name = os.path.basename(root_dir)
        self.get_frames_chosen = get_frames_chosen

    def __len__(self):
        return len(self.patient_vid_ids_with_labels)

    def __getitem__(self, idx):
        patient_zone_id, label = self.patient_vid_ids_with_labels[idx]
        patient_zone_id_splits =patient_zone_id.split("_")
        frames_folder = os.path.join(self.root_dir, *patient_zone_id_splits)
        if self.get_frames_chosen:
            frame_paths, chosen_frames = self.get_gaussian_distributed_frames(os.listdir(frames_folder))
        else:
            frame_paths = self.get_gaussian_distributed_frames(os.listdir(frames_folder))

        frames = []
        for path in frame_paths:
            img = Image.open(os.path.join(frames_folder,path)).convert('RGB')
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        frames_tensor = torch.stack(frames)  # (T, C, H, W)

        if self.radon_type:
            radon_values =[]
            for i, path in enumerate(frame_paths):
                img_path = os.path.join(frames_folder, path)
                gray = cv2.cvtColor(cv2.resize(cv2.imread(img_path), (224, 224)), cv2.COLOR_BGR2GRAY)
                radon_values.append(self.get_radon_values_from_sinogram(os.path.join(frames_folder,path),gray))
            radon_values_tensor=torch.stack(radon_values)
            return frames_tensor, radon_values_tensor, label, patient_zone_id
        if self.get_frames_chosen:
            return frames_tensor, label, patient_zone_id, chosen_frames
        return frames_tensor, label, patient_zone_id 
    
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
        if self.get_frames_chosen:
            return frame_paths, chosen
        return frame_paths

    def get_radon_values_from_sinogram(self, path, gray):
        sinogram_path = path.replace(self.data_set_name, self.data_set_name+'_Radon')
        a_peaks = get_peaks(sinogram_path=sinogram_path, angle_min=80, angle_max=100, top_k=2, threshold=0.75)
        y_cut_value = get_cut_y_value(a_peaks, gray)
        if self.radon_type == 1:
            b_peaks = get_peaks(sinogram_path=sinogram_path, angle_min=130, angle_max=230, top_k=2, threshold=0.55)
            return get_highest_five_lines(b_peaks, y_cut_value, gray)
        elif self.radon_type == 2:
            intensities = get_mean_line_intensitie_across_angles(sinogram_path, gray,y_cut_value,angle_min=130, angle_max=230)
            return intensities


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

    return torch.tensor(line_intensities_mean)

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
        bin_data.setdefault(bin_idx, []).append((line_intensity_mean, theta_deg))

    if not bin_data:
        return _fixed_len_tensor([0] * (2 * max_lines), 2 * max_lines)

    # compute mean intensity per bin, keep best line in that bin
    bin_results = []
    for bin_idx, vals in bin_data.items():
        mean_val = np.mean([v[0] for v in vals])  # average intensity in this bin
        best_line_intensity, best_theta = max(vals, key=lambda x: x[0])  # highest-intensity line in this bin
        # convert back to orig value
        best_theta = 360 - best_theta
        bin_results.append((mean_val, best_theta))

    bin_results.sort(key=lambda x: x[0], reverse=True)
    return_intensity = []
    return_degree = []
    for i, (mean_val, best_theta) in enumerate(bin_results[:max_lines]):
        return_intensity.append(mean_val)
        return_degree.append(best_theta)
    return_intensity = _fixed_len_tensor(return_intensity, max_lines)
    return_intensity = (return_intensity - (55.59) ) / 27.82

    return_degree = _fixed_len_tensor(return_degree, max_lines, fill = 180)
    return_degree = (return_degree - 130) / (230 - 130)

    
    return torch.cat((return_intensity, return_degree), dim=0)
        
def get_cut_y_value(a_peaks, gray, y_deg=5):
    # get all lines that are in y-bin rang e and return the y value with the more sum intenities of the pixels across the lines in that bin
    bin_data = {}
    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    for rho, theta_deg, val in a_peaks:
        theta_deg = 360-theta_deg
        theta = np.deg2rad(theta_deg)
        a, b = np.cos(theta), np.sin(theta)
        rho_shifted = rho - (h / 2)
        x0 = a * rho_shifted + center[0]
        y0 = b * rho_shifted + center[1]
        pt1 = (int(x0 + 1000 * (-b)), int(y0 + 1000 * (a)))
        pt2 = (int(x0 - 1000 * (-b)), int(y0 - 1000 * (a)))
    
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.line(mask, pt1, pt2, 255, thickness=1)
        line_intensity_mean = np.mean(gray[mask == 255])
        mid_y = int((pt1[1] + pt2[1]) / 2)
        bin_idx = int(mid_y // y_deg)
        bin_data.setdefault(bin_idx, []).append((line_intensity_mean, pt1, pt2, mid_y))
    
    if not bin_data:
        return h // 2

    highest_sum_val = -1
    best_cut_y = -1
    for bin_idx, vals in bin_data.items():
        sum_val = np.sum([v[0] for v in vals])  # sum of mean line intensities in this bin
        best_mid_y = int(np.mean([v[-1] for v in vals]))
        if sum_val > highest_sum_val:
            highest_sum_val = sum_val
            best_cut_y = best_mid_y
    return best_cut_y

def get_peaks(sinogram_path, angle_min=130, angle_max=230, top_k=1, threshold=0.75):
    # get top k lines for each angle if its more than a specific threshold
    S = cv2.imread(sinogram_path, cv2.IMREAD_GRAYSCALE)  # (rho_bins, n_angles)
    try:
        n_angles = S.shape[1]
    except Exception as e:
        print("error in ", sinogram_path)
    theta = np.linspace(0., 360., n_angles, endpoint=False)

    mask = (theta >= angle_min) & (theta <= angle_max)
    Ssub = S[:, mask]
    thetas = theta[mask]
    peaks = []
    for i, ang in enumerate(thetas):
        col = Ssub[:, i]
        idxs = np.argsort(col)[-top_k:][::-1]
        vals = (col[idxs].astype(np.float32) / 255.0)
        keep = vals >= threshold
        for r, v in zip(idxs[keep], vals[keep]):
            peaks.append((int(r), float(ang), float(v)))
    return np.array(peaks, dtype=np.float32) if peaks else np.empty((0,3), np.float32)

def collate_videos(batch):

    """
    batch: list of (video[T,C,H,W], label, video_id)
    Returns:
        videos_padded: (B, T_max, C, H, W) (tensor)
        lengths: (B,) number of valid frames per video (tensor)
        labels: (B,) (tensor)
        attn_mask: (B, T_max) with 1 for valid frames and 0 for padded (tensor)
        ids: list of video_ids (len B) (list)
    """
    radon = False
    if len(batch[0]) == 4:
        radon = True
        # print("change here when wanting to use radon")
        # videos, labels, ids, chosen_frames = zip(*batch)
        videos, radon_values, labels, ids = zip(*batch)  # lists/tuples
    else:
        videos, labels, ids = zip(*batch)  # lists/tuples

    lengths = torch.tensor([v.size(0) for v in videos], dtype=torch.long)
    # pad along time (dim=0) and put batch first
    videos_padded = pad_sequence(videos, batch_first=True)  # (B, T_max, C, H, W)
    T_max = videos_padded.size(1)

    # attention mask: 1 for real frames, 0 for padded
    attn_mask = torch.arange(T_max).unsqueeze(0) < lengths.unsqueeze(1)  # (B,T_max)
    attn_mask = attn_mask.to(torch.bool)

    labels = torch.tensor(labels, dtype=torch.long)

    if radon:
        radon_values_padded =  pad_sequence(radon_values, batch_first=True)
        return videos_padded, lengths, labels, attn_mask, list(ids), radon_values_padded
        # Change the commented to when you anted to return the chosen frames
        # return videos_padded, lengths, labels, attn_mask, list(ids), chosen_frames
    return videos_padded, lengths, labels, attn_mask, list(ids)

def normalize(arr, mean, std):
    mean = torch.as_tensor(mean, dtype=arr.dtype, device=arr.device)
    std = torch.as_tensor(std, dtype=arr.dtype, device=arr.device)
    return (arr - mean) / std

class FixedMixStratifiedBatchSampler:
    """
    Stratified batches with fixed per-class counts.
    - per_batch[c]: items of class c per batch (e.g., [2,2,2,2])
    - target[c]: items of class c per epoch (e.g., [200,200,200,200])
    - window_class cycles through contiguous windows of size target[window_class] across epochs.
    """
    def __init__(
        self,
        labels: Sequence[int],
        num_classes: int,
        per_batch: Sequence[int],
        target: int,
        window_class: int = 0,
        shuffle_within: bool = True,
        seed: Optional[int] = None,
    ):
        # assert len(per_batch) == num_classes and len(target) == num_classes

        assert target % per_batch== 0
        bc = target // per_batch
        
        self.batches_per_epoch = bc
        self.labels = labels
        self.num_classes = num_classes
        self.per_batch = per_batch
        self.target = target
        self.window_class = window_class
        self.shuffle_within = shuffle_within
        self.epoch = 0
        self.rng = random.Random(seed)

        self.class_indices: Dict[int, List[int]] = {c: [] for c in range(num_classes)}
        for i, y in enumerate(labels):
            self.class_indices[y].append(i)

    def __len__(self) -> int:
        return self.batches_per_epoch

    def _window(self, arr: List[int], start: int, n: int) -> List[int]:
        if not arr: return []
        L = len(arr)
        return [arr[(start + i) % L] for i in range(n)]

    def __iter__(self) -> Iterable[List[int]]:
        # Build per-class pools for this epoch
        pools: Dict[int, List[int]] = {}
        wc, need_wc = self.window_class, self.target
        start = (self.epoch * need_wc) % len(self.class_indices[wc])

        for c in range(self.num_classes):
            idxs = self.class_indices[c]
            need = self.target
            if c == wc:
                selected = self._window(idxs, start, need)  # contiguous, ordered
                if self.shuffle_within: self.rng.shuffle(selected)
            else:
                if len(idxs) >= need:
                    selected = idxs[:]  # without replacement
                    if self.shuffle_within: self.rng.shuffle(selected)
                    selected = selected[:need]
                else:
                    if not idxs: raise ValueError(f"Class {c} has no samples.")
                    selected = [self.rng.choice(idxs) for _ in range(need)]  # oversample
                    if self.shuffle_within: self.rng.shuffle(selected)
            pools[c] = selected

        # Emit batches
        for _ in range(self.batches_per_epoch):
            batch = []
            for c in range(self.num_classes):
                take = self.per_batch
                batch += pools[c][:take]
                del pools[c][:take]
            yield batch

        self.epoch += 1

if __name__ == "__main__":
    from tqdm import tqdm
    print("inside main")
    splits_dir = '/l/users/alya.almsouti/Ultrasound/3_Classes'
    root_dir='/l/users/alya.almsouti/Ultrasound/Lung_Database_Frames'
    labels_csv_path = os.path.join(splits_dir, 'data_patient_zone_with_labels.csv')
    csv_file_path = os.path.join(splits_dir, 'splits.csv')
    csv_file = pd.read_csv(csv_file_path)
    labels_df = pd.read_csv(labels_csv_path)
    print("what")
    val_transforms = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((224,224),interpolation=str_to_pil_interp('bicubic'),),
            T.ToTensor(),
            T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD),),
        ]
    )
    print("is")
    for split in range(0, 5):
        print('taking')
        train_set_ids = csv_file[csv_file['split'] != split]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == split]['Patient_ID'].tolist()
        ('time')
        train_set = GroupedVideoDataset(root_dir,train_set_ids,labels_df, transform=val_transforms, radon_type = 2)
        a = 0
        for t in tqdm(train_set):
            a += 1
        val_set = GroupedVideoDataset(root_dir,val_set_ids,labels_df, transform=val_transforms)
        for t in tqdm(val_set):
            a += 1

        # train_loader = DataLoader(
        #     train_set,
        #     batch_size=2,
        #     shuffle=True,
        #     num_workers=1,
        #     collate_fn=collate_videos,
        #     pin_memory=True,
        #     drop_last=False,
        # )
        # val loader
        break
        print(len(train_set))
        print(len(val_set))
        print('-'*70)