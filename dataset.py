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
import pandas as pd
from torchvision import transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from torch.utils.data import DataLoader
class GroupedVideoDataset(Dataset):
    def __init__(self,root_dir, patinets_list, labels_df, max_len=25, num_classes=5,return_radon=False,transform=None):
        self.patient_vid_ids_with_labels = []
        for row in labels_df.itertuples(index=False):
            if row.Patient_Zone_ID.split("_")[0] in patinets_list:
                self.patient_vid_ids_with_labels.append((row.Patient_Zone_ID, row.label))
        # print('REMOVE me!')
        # self.patient_vid_ids_with_labels = self.patient_vid_ids_with_labels[:100]
        self.root_dir=root_dir
        self.labels = [x for _, x in self.patient_vid_ids_with_labels]
        self.max_len = max_len
        self.return_radon = return_radon
        self.transform = transform

    def __len__(self):
        return len(self.patient_vid_ids_with_labels)

    def __getitem__(self, idx):
        patient_zone_id, label = self.patient_vid_ids_with_labels[idx]
        patient_zone_id_splits =patient_zone_id.split("_")
        frames_folder = os.path.join(self.root_dir, *patient_zone_id_splits)
        frame_paths = self.get_gaussian_distributed_frames(os.listdir(frames_folder))

        frames = []
        for path in frame_paths:
            img = Image.open(os.path.join(frames_folder,path)).convert('RGB')
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        frames_tensor = torch.stack(frames)  # (T, C, H, W)

        if self.return_radon:
            radons = []
            print('ok')
            return frames_tensor, radons, label, patient_zone_id
        return frames_tensor, label, patient_zone_id
    
    def get_gaussian_distributed_frames(self, frame_paths):
        frame_paths = sorted(
            frame_paths,
            key=lambda x: int(x.split(".")[0].split('_')[-1])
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
        return frame_paths

    def get_radon_values_from_sinogram(self, path, angle_min = 130, angle_max = 230):
        # TODO change it tho do want i wand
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
    splits_dir = '/l/users/alya.almsouti/Ultrasound/5_Classes'
    root_dir='/l/users/alya.almsouti/Ultrasound/Lung_Database_Frames'
    labels_csv_path = os.path.join(splits_dir, 'data_patient_zone_with_labels.csv')
    csv_file_path = os.path.join(splits_dir, 'splits.csv')
    csv_file = pd.read_csv(csv_file_path)
    labels_df = pd.read_csv(labels_csv_path)
    val_transforms = T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((224,224),interpolation=str_to_pil_interp('bicubic'),),
            T.ToTensor(),
            T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD),),
        ]
    )
    for split in range(0, 5):
        train_set_ids = csv_file[csv_file['split'] != split]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == split]['Patient_ID'].tolist()
        
        train_set = GroupedVideoDataset(root_dir,train_set_ids,labels_df, transform=val_transforms)
        val_set = GroupedVideoDataset(root_dir,val_set_ids,labels_df, transform=val_transforms)
        train_loader = DataLoader(
            train_set,
            batch_size=2,
            shuffle=True,
            num_workers=1,
            collate_fn=collate_videos,
            pin_memory=True,
            drop_last=False,
        )
        # val loader
        print(len(train_set))
        print(len(val_set))
        print('-'*70)