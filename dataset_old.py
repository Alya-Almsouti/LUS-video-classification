from torch.utils.data import Dataset
import os
import torch
import numpy as np
from PIL import Image
import pickle
from collections import defaultdict, Counter
from torch.nn.utils.rnn import pad_sequence
import random
from sklearn.model_selection import StratifiedKFold
from typing import Iterable, List, Sequence, Optional, Dict


class GroupedVideoDataset(Dataset):
    def __init__(self, root_dir, max_len=750, num_classes=5,get_radon=False,transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.video_to_frames = defaultdict(list)
        self.video_labels = {}
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(sorted(os.listdir(self.root_dir)))}

        if num_classes == 4 or num_classes == 2:
            del self.class_to_idx['4']
        if num_classes == 3:
            del self.class_to_idx['4']
            del self.class_to_idx['0']
            mapping = {'1': 0, '2': 1, '3': 2}
            self.class_to_idx = {cls_name: mapping[cls_name] for cls_name in self.class_to_idx if cls_name in mapping}
        self.max_len = max_len
        for cls_name in self.class_to_idx:
            class_dir = os.path.join(self.root_dir, cls_name)
            for fname in sorted(os.listdir(class_dir)):
                video_id = '_'.join(fname.split('_')[:2])
                full_path = os.path.join(class_dir, fname)
                self.video_to_frames[video_id].append(full_path)
                if video_id not in self.video_labels:
                    label = self.class_to_idx[cls_name]
                    if num_classes==2:
                        label = label if label == 0 else 1
                    self.video_labels[video_id] = label

        self.video_ids = list(self.video_to_frames.keys())
        self.labels = [self.video_labels[vid] for vid in self.video_ids]

        self.get_radon = get_radon
        if self.get_radon:
            self.data_set_name = os.path.basename(os.path.dirname(self.root_dir))
            self.radon_dataset_name = self.data_set_name+'_Radon'

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, idx):
        video_id = self.video_ids[idx]
        frame_paths = sorted(
            self.video_to_frames[video_id],
            key=lambda x: int(x.split('/')[-1].split("frame")[-1].split(".")[0])
        )
        n = len(frame_paths)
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
            
            

        label = self.video_labels[video_id]
        frames = []
        radon_values = []
        for path in frame_paths:
            img = Image.open(path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            frames.append(img)
            
        
        frames_tensor = torch.stack(frames)  # (T, C, H, W)
        if self.get_radon:
            radon_values = []
            for path in frame_paths:
                radon_values.append(self.get_radon_values_from_sinogram(path))
            radon_values_tensor = torch.stack(radon_values)
            return frames_tensor, radon_values_tensor, label, video_id
        
        return frames_tensor, label, video_id

    def get_radon_values_from_sinogram(self, path, angle_min = 130, angle_max = 230):
        sinogram_path = path.replace(self.data_set_name, self.radon_dataset_name)
        sinogram = np.array(Image.open(sinogram_path))
        n_angles = sinogram.shape[1]
        theta = np.linspace(0., 360., n_angles, endpoint=False)
        mask = (theta >= angle_min) & (theta <= angle_max)
        sinogram_sub = sinogram[:, mask]
        peaks = sinogram_sub.max(axis=0).astype(np.float32)
        peaks = peaks / 255.0
        return torch.tensor(peaks)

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
    return videos_padded, lengths, labels, attn_mask, list(ids)




    # def __getitem__(self, idx):
    #     video_id = self.video_ids[idx]
    #     frame_paths = sorted(
    #         self.video_to_frames[video_id],
    #         key=lambda x: int(x.split('/')[-1].split("frame")[-1].split(".")[0])
    #     )
    #     n = len(frame_paths)
    #     m = self.max_len
    #     if n > m:
    #         start = m//2
    #         end = n - m//2
    #         mu = (start + end) / 2          
    #         sigma = 25          
    #         rand_num = int(round(random.gauss(mu, sigma)))
    #         rand_num = max(start, min(end, rand_num))
    #         frames_start = rand_num - m//2
    #         frames_end = rand_num + m//2
    #         frame_paths = frame_paths[frames_start:frames_end]

    #     label = self.video_labels[video_id]
    #     frames = []
    #     for path in frame_paths:
    #         img = Image.open(path).convert('RGB')
    #         if self.transform:
    #             img = self.transform(img)
    #         frames.append(img)
        
    #     frames_tensor = torch.stack(frames)  # (T, C, H, W)
    #     return frames_tensor, label, video_id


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