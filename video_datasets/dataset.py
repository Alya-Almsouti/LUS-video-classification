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

# hmbd4
# label_map = {4:0, 9:1, 20:2, 32:3}
label_map = {9:0, 32:1, 42:2, 43:3}

# uvf
# label_map = {0:0, 1:1, 2:2, 5:3}

class GroupedVideoDataset(Dataset):
    def __init__(self,root_dir, patients_list, labels_df, max_len, num_classes,transform=None,label_col=None, get_frames_chosen = False, masks = False, masks_df=None):
        self.patient_vid_ids_with_labels = []
        for row in labels_df.itertuples(index=False):
            patient_id = '_'.join(row.Patient_Zone_ID.split("_")[:-1])
            # print("needs to be changed")
            # patient_id = row.Patient_Zone_ID
            if patient_id in patients_list:

                id, frames_path = row.Patient_Zone_ID, row.frames_path
                if label_col  == 'severity_label':
                    label = row.severity_label
                elif label_col == 'covid_label':
                    label = row.covid_label
                else:
                    label = row.label
                # id, label, frames_path = row.setup, row.label, row.frames_path
                # print("CHANGE THIS LINEEE!!!")
                # label = label_map[label]
                self.patient_vid_ids_with_labels.append((id, label, frames_path))

        self.root_dir=root_dir
        self.labels = [x for _, x, _ in self.patient_vid_ids_with_labels]
        self.max_len = max_len
        self.transform = transform
        self.data_set_name = os.path.basename(root_dir)
        self.get_frames_chosen = get_frames_chosen
        self.masks = masks
        self.masks_df = masks_df
        self.kernel = np.ones((3, 3), np.uint8)

    def __len__(self):
        return len(self.patient_vid_ids_with_labels)

    def __getitem__(self, idx):

        patient_zone_id, label, frames_path = self.patient_vid_ids_with_labels[idx]
        patient_zone_id_splits =patient_zone_id.split("_")

        frames_folder = os.path.join(self.root_dir, *patient_zone_id_splits)
        # frames_folder = os.path.join(self.root_dir, frames_path.split('.')[0])
        # frames_folder = os.path.join(self.root_dir, frames_path)
        
        if self.masks:
            valid_masks_number = self.masks_df[self.masks_df['patient_zone_id'] == patient_zone_id]['mask_number'].tolist()

        frame_paths, chosen_frames = self.get_gaussian_distributed_frames([path for path in os.listdir(frames_folder) if path != 'masks'])

        frames = []
        masks = []
        for path in  frame_paths:
            img = Image.open(os.path.join(frames_folder,path)).convert('RGB')
            frame_number = int(path.split(".")[0].split("_")[-1])

            if self.masks:
                if (frame_number + 1) in valid_masks_number:
                    mask_path = self.masks_df[(self.masks_df['patient_zone_id'] == patient_zone_id) & (self.masks_df['mask_number'] == frame_number+1)]['mask_path'].iloc[0]
                    mask = Image.open(mask_path).convert("L")
                    # Apply open then close
                    mask = (np.array(mask) > 0).astype(np.uint8) * 255
                    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
                    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
                    mask = Image.fromarray(mask, "L")
                else:
                    mask = Image.new("L", img.size, 0)
            if self.transform:
                if self.masks:
                    img, mask = self.transform(img, mask)
                    masks.append(mask)
                else:
                    img = self.transform(img)
            
            frames.append(img)


        frames_tensor = torch.stack(frames)  # (T, C, H, W)

        if self.masks:
            masks_tensor = torch.stack(masks)
            # convert from 3 to 1 channel
            masks_tensor = masks_tensor.mean(dim=1, keepdim=True)
            return frames_tensor, masks_tensor, label, patient_zone_id 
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
            if self.max_len == 1:
                center = int(center)
                return [frame_paths[center]], center
            # Gaussian weights centered in the middle
            weights = np.exp(-0.5 * ((indices - center) / sigma) ** 2)
            weights /= weights.sum()
            rng = np.random.default_rng()
            chosen = np.sort(rng.choice(n, self.max_len, replace=False, p=weights))
            frame_paths = [frame_paths[i] for i in chosen]  

        return frame_paths, chosen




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
    get_masks = False
    if len(batch[0]) == 4:
        get_masks = True
        # print("change here when wanting to use masks")
        # videos, labels, ids, chosen_frames = zip(*batch)
        videos, masks, labels, ids = zip(*batch)  # lists/tuples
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

    if get_masks:
        masks_padded =  pad_sequence(masks, batch_first=True)
        return videos_padded, lengths, labels, attn_mask, list(ids), masks_padded
        # Change the commented to when you anted to return the chosen frames
        # return videos_padded, lengths, labels, attn_mask, list(ids), chosen_frames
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
    from tqdm import tqdm
    print("inside main")
    splits_dir = '/home/alyaalmsouti/lungus_dataset/removed_healthy_for_unhealthy/5_fold/4_Classes'
    root_dir='/home/alyaalmsouti/lungus_dataset/Lung_Database_Frames'
    labels_csv_path = os.path.join(splits_dir, 'data_patient_zone_with_labels.csv')
    csv_file_path = os.path.join(splits_dir, 'splits.csv')
    csv_file = pd.read_csv(csv_file_path)
    labels_df = pd.read_csv(labels_csv_path)
    cfg = {"img_size": 224}
    val_transforms = T.Compose(
            [
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((cfg['img_size'], cfg['img_size']),interpolation=str_to_pil_interp('bicubic'),),
                T.RandomApply([T.RandomResizedCrop(cfg['img_size'], scale=(0.7, 1.0))], p=0.8),
                T.RandomHorizontalFlip(0.5),
                T.RandomApply([T.RandomRotation(degrees=10)], p=0.8),
                T.ToTensor(),
                # T.Lambda(lambda x: add_speckle_noise(x) if random.random() < 0.8 else x),
                T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN),std=torch.tensor(IMAGENET_DEFAULT_STD),),
            ]
        )
    mask_paths_csv_path = '/home/alyaalmsouti/lungus_dataset/all_masks_with_clean_marked.csv'
    mask_paths_df = pd.read_csv(mask_paths_csv_path)
    mask_paths_df = mask_paths_df[mask_paths_df['valid']]
    mask_paths_df['mask_path'] = mask_paths_df['mask_path'].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point",
        "/home/alyaalmsouti/lungus_dataset/Lung_Database_Frames",
        regex=False
    )
    mask_paths_df['mask_path'] = mask_paths_df['mask_path'].str.replace(
        r"/z(\d+)/", r"/Z\1/", regex=True
    )
    mask_paths_df["mask_number"] = (
        mask_paths_df["mask_path"]
        .str.split("/")
        .str[-1]
        .str.split(".")
        .str[0]
        .astype(int)
    )
    for split in range(0, 5):
        train_set_ids = csv_file[csv_file['split'] != split]['Patient_ID'].tolist()
        val_set_ids = csv_file[csv_file['split'] == split]['Patient_ID'].tolist()
        train_set = GroupedVideoDataset(root_dir,train_set_ids,labels_df, transform=val_transforms, masks = True, masks_df=mask_paths_df)
        for tt in train_set:
            continue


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