from torch.utils.data import Dataset
import os
import torch
import numpy as np
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
import torchvision.transforms.v2 as T 
import cv2
import json
import random

def get_points(mask):
    _, ys, xs = np.where(mask > 0)
    _, h, w = mask.shape

    if len(xs) == 0:
        return [[0, 0]], [0]
    center_x = xs.mean() 
    center_y = ys.mean()

    min_y, max_y = ys.min(), ys.max()

    thresh_y, thresh_x = 25 , 25
    points = [[center_x, center_y]]
    
    points.append([center_x, max(0, min_y - thresh_y)])
    points.append([max(0, center_x - thresh_x), min(h, max_y + thresh_y)])
    points.append([min(w, center_x + thresh_x), min(h, max_y + thresh_y)])
    return points, [1, 0, 0, 0]

def collate_fn(batch):
    imgs, masks, paths, pts, pt_z_num_id = zip(*batch)

    points, labels = zip(*pts)

    imgs = torch.stack(imgs)
    masks = torch.stack(masks)

    points = pad_sequence(
        [torch.tensor(p, dtype=torch.float32) for p in points],
        batch_first=True,
        padding_value=-1.0
    )

    labels = pad_sequence(
        [torch.tensor(l, dtype=torch.long) for l in labels],
        batch_first=True,
        padding_value=-1
    )

    return imgs, masks, paths, (points, labels), pt_z_num_id

class GroupedVideoDataset(Dataset):
    def __init__(self, patients_list, mask_paths_csv,transform=None, get_points = False):
        self.patient_vid_ids_with_mask_paths = []
        for row in mask_paths_csv.itertuples(index=False):
            if row.patient in patients_list:
                id, mask_path = row.patient_zone_id, row.mask_path
                self.patient_vid_ids_with_mask_paths.append((id, mask_path))

        rng = random.Random(42)
        rng.shuffle(self.patient_vid_ids_with_mask_paths)
        self.transform = transform
        self.kernel = np.ones((3, 3), np.uint8)

        self.get_points = get_points
        if self.get_points:
            json_path = '/l/users/alya.almsouti/lungus_dataset/masks_stuff/annotators_outputs_29-12_2025/merged.json'
            with open(json_path, "r") as f: 
                self.annotators_dict = json.load(f)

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

        if self.get_points:
            splits = mask_path.split('/')
            mask_num = int(splits[-1].split('.')[0])
            pt_z_num_id = f'{splits[5]}_{splits[6]}_{mask_num}'
            if pt_z_num_id in self.annotators_dict.keys() and len(self.annotators_dict[pt_z_num_id]['labels']) > 0:
                points_dict = self.annotators_dict[pt_z_num_id]
                points = points_dict['points'], points_dict['labels']
            else:
                points = get_points(np.array(mask))
            return img, mask, mask_path, points, pt_z_num_id

        return img, mask, mask_path


       