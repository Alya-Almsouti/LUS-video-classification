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

random.seed(42)
class FrameDataset(Dataset):
    def __init__(self,root_dir, patients_list, labels_df,label_col = None,transform=None):
        self.patient_vid_frame_ids_with_labels = []

        for row in labels_df.itertuples(index=False):
            patient_id = '_'.join(row.Patient_Zone_ID.split("_")[:-1])
            if patient_id in patients_list:
                id = row.Patient_Zone_ID
                if label_col  == 'severity_label':
                    label = row.severity_label
                elif label_col == 'covid_label':
                    label = row.covid_label
                else:
                    label = row.label

                splits = id.split("_")
                # frames_folder_dir = os.path.join(root_dir, *id.split("_"))
                frames_folder_dir = os.path.join(root_dir, 'lus_frames', splits[1], splits[2])
                frames_folder = os.listdir(frames_folder_dir)
                for frame in frames_folder:
                    if frame == 'masks':
                        continue
                    frame_id = int(frame.split(".")[0].split("_")[-1])
                    id_with_frame =f'{id}_{frame_id}'

                    frame_path = os.path.join(frames_folder_dir, frame)
                    
                    self.patient_vid_frame_ids_with_labels.append((id_with_frame, label, frame_path))

        random.shuffle(self.patient_vid_frame_ids_with_labels)  
        self.root_dir=root_dir
        self.labels = [label for _, label, _ in self.patient_vid_frame_ids_with_labels]
        self.transform = transform
        self.data_set_name = os.path.basename(root_dir)

    def __len__(self):
        return len(self.patient_vid_frame_ids_with_labels)

    def __getitem__(self, idx):

        patient_zone_frame_id, label, frame_path = self.patient_vid_frame_ids_with_labels[idx]
        img = Image.open(frame_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label, patient_zone_frame_id
    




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