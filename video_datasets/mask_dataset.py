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
import cv2
import math
class GroupedVideoDataset(Dataset):
    def __init__(self, patients_list, mask_paths_csv,transform=None):
        self.patient_vid_ids_with_mask_paths = []
        for row in mask_paths_csv.itertuples(index=False):
            if row.patient in patients_list:
                id, mask_path = row.patient_zone_id, row.mask_path
                self.patient_vid_ids_with_mask_paths.append((id, mask_path))
        self.transform = transform
        self.kernel = np.ones((3, 3), np.uint8)

    def __len__(self):
        return len(self.patient_vid_ids_with_mask_paths)

    def __getitem__(self, idx):
        _, mask_path = self.patient_vid_ids_with_mask_paths[idx]
        mask_num = int(os.path.basename(mask_path).split(".")[0])
        frame_path = os.path.join(os.path.dirname(os.path.dirname(mask_path)), f'frame_{mask_num-1}.jpg')

        img = Image.open(frame_path).convert('RGB')
        mask = Image.open(mask_path).convert("L")
        # apply open then close
        mask = (np.array(mask) > 0).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        mask = Image.fromarray(mask, "L")


        if self.transform:
            img, mask = self.transform(img, mask)
            mask = mask[0:1, :, :]

        return img, mask, mask_path


       