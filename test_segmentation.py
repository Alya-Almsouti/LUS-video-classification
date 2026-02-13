# test_masks.py
import os
from pathlib import Path
from datetime import datetime
from PIL import Image
import cv2
import imageio.v3 as iio
import imageio
import torch
import csv
import torchvision.transforms.v2 as T
import pandas as pd
import numpy as np
from timm.data.transforms import str_to_pil_interp
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import segmentation_models_pytorch as smp
from utils.core import set_seed, count_trainable_params
import torch.nn.functional as F
from tqdm import tqdm 
import shutil
# --- minimal config (reuse values from your training script) ---
CFG = {
    
    "splits_dir":"/data/alyaalmsouti/lungus_dataset/removed_healthy_from_unhealthy_new/5_fold/5_Classes/splits.csv",
    "labels_dir": "/data/alyaalmsouti/lungus_dataset/removed_healthy_from_unhealthy_new/5_fold/4_Classes/data_patient_zone_with_labels.csv",
    "masks_csv_path": "/data/alyaalmsouti/lungus_dataset/masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv",
    "frames_root": "/data/alyaalmsouti/lungus_dataset/Lung_Database_Frames",
    "img_size": 224,
    "device": "cuda:2" if torch.cuda.is_available() else "cpu",
    "batch_size": 32,
    "num_workers": 2,
    "backbone": "resnet18",
    # "state_dict_path": "/home/alyaalmsouti/VideoWise/checkpoints/unet_20251230_171852/fold_3/best.pt",
    "state_dict_path": "/data/alyaalmsouti/checkpoints/unet_new_20260211_091530/fold_1/best.pt",
    "save_dir": "/home/alyaalmsouti/VideoWise/predictions",
    "threshold": 0.5,
    "seed": 42,
}


def denormalize(img):
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(3,1,1)
    std = torch.tensor(IMAGENET_DEFAULT_STD).view(3,1,1)
    return img * std + mean


def overlay_mask(image, mask, alpha=0.4, color="red"):
    overlay = image.clone()
    if color == "red":
        overlay[0] = torch.clamp(overlay[0] + alpha * mask.squeeze(0), 0, 1)
    if color == "green":
        overlay[1] = torch.clamp(overlay[1] + alpha * mask.squeeze(0), 0, 1)
    return overlay

# --- transforms (same as val in training) ---
val_transforms = T.Compose(
    [
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((CFG['img_size'], CFG['img_size']), interpolation=str_to_pil_interp('bicubic')),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ]
)

def dice_score(preds, targets, eps=1e-7):
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return dice.cpu().numpy()

def load_checkpoint_to_model(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only = True)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"], strict = True)
    else:
        model.load_state_dict(ckpt, strict = True)
    return model

def main():
    predicted_videos = os.listdir("/home/alyaalmsouti/VideoWise/predictions/videos")
    predicted_ids = ['_'.join(x.split('_')[:2]) for x in predicted_videos]
    print(predicted_ids)
    cfg = CFG
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    print("device:", device)

    labels_df = pd.read_csv(cfg["labels_dir"])
    masks_df = pd.read_csv(cfg["masks_csv_path"])
    # df = masks_df.drop_duplicates()
    # print(len(masks_df), len(df))
    valid_ids = masks_df[masks_df['valid']]['patient_zone_id'].unique()
    in_valid_ids = [idd for idd in masks_df['patient_zone_id'].unique() if idd not in valid_ids]


    model = smp.Unet(
        encoder_name=cfg.get("backbone", "resnet18"),
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    )
    model.to(device)
    print(f"Model params (M): {count_trainable_params(model)/1e6:.2f}")

    model = load_checkpoint_to_model(model, cfg["state_dict_path"], device)
    model.eval()

    # samples = 250
    # start = 750
    # print('len label df:', len(labels_df))
    # labels_df_15 = labels_df[start:]

    predictions_save_path = 'predictions/videos'
    os.makedirs(predictions_save_path, exist_ok = True)
    # in_valid_ids_subset = in_valid_ids[:100]
    for i, patient_zone_id in tqdm(enumerate(in_valid_ids), total=len(in_valid_ids), desc = "Processing"):
        frames_folder_path = os.path.join("/data/alyaalmsouti/lungus_dataset/Lung_Database_Frames", *patient_zone_id.split('_'))

        
    # for _, row in tqdm(labels_df_15.iterrows(), total=len(labels_df_15), desc = "Processing"):
    #     frames_folder_path= row.frames_path.replace("/l/users/alya.almsouti/Ultrasound/", "/home/alyaalmsouti/lungus_dataset/")
    #     video_name_id = '_'.join(frames_folder_path.split('/')[5:])
        if f'{patient_zone_id}.mp4' in predicted_ids:
            continue

        frame_paths = os.listdir(frames_folder_path)
        print(frames_folder_path)
        if 'masks' in frame_paths:
            shutil.rmtree(os.path.join(frames_folder_path, 'masks'))

        masks_new_path = os.path.join(frames_folder_path, 'masks')
        mask_overlay_path = frames_folder_path.replace('Lung_Database_Frames', 'Lung_Database_Frames_Overlay_2')


        frame_paths = [f for f in frame_paths if f != "masks"]

        frame_paths = sorted(
            frame_paths,
            key=lambda x: int(x.split(".")[0].split('_')[-1])
        )
        frames = []
        frames_bf = []
        original_sizes = None
        for path in frame_paths:
            img = Image.open(os.path.join(frames_folder_path,path)).convert('RGB')
            frames_bf.append(img)
            original_sizes = img.size[::-1]
            img = val_transforms(img)
            frames.append(img)
        if len(frames) > 500:
            continue
        frames_tensor = torch.stack(frames).to(device)
        with torch.no_grad():
            logits = model(frames_tensor)                           # [B,1,H,W]
            probs = torch.sigmoid(logits)
            preds = (probs > cfg["threshold"]).float()
            fg = probs > cfg["threshold"]
            # avg_conf = probs[fg].mean().item() if fg.any() else 0.0
            # video_name_id_with_conf = video_name_id + f"_{avg_conf:.3f}"
       
        T, _, H, W = preds.shape
        fps = 40  # change if needed

        os.makedirs(masks_new_path, exist_ok=True)
        os.makedirs(mask_overlay_path, exist_ok=True)
        H_orig, W_orig = original_sizes
        frames_to_write = []

        # with open(cfg["masks_csv_path"], "a", newline="") as f:
        #     writer = csv.writer(f)
        for t in range(T):
            # original image (unnormalized)
            img = denormalize(frames_tensor[t].cpu()).clamp(0, 1)
            img = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            img = np.array(frames_bf[t])

            mask = preds[t:t+1]  # [1,1,h,w]
            mask = F.interpolate(
                mask,
                size=(H_orig, W_orig),
                mode="nearest"
            )[0, 0].cpu().numpy()
                # mask = preds[t, 0].cpu().numpy()

                # print(mask.shape)
                # print(img.shape)
                # red overlay
            overlay = img.copy()
            overlay[mask == 1] = [255, 0, 0]
            blended = cv2.addWeighted(img, 0.6, overlay, 0.4, 0)

                # save mask and overlay
            name = f"{t+1:05d}"
            mask_path = os.path.join(masks_new_path, f"{name}.png")

            cv2.imwrite(mask_path, mask * 255)

            if mask.mean() <= 0.1:
                overlay_path = os.path.join(mask_overlay_path, f"{name}.jpg")
                cv2.imwrite(overlay_path,cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

            frames_to_write.append(blended)


        with imageio.get_writer(
            os.path.join(predictions_save_path, f'{patient_zone_id}.mp4'),
            format="ffmpeg",
            fps=fps,
            codec="libx264",
            macro_block_size=None
        ) as writer:
            for frame in frames_to_write:
                writer.append_data(frame)
        print(f"Saved video: {os.path.join(predictions_save_path, f'{patient_zone_id}.mp4')}")
        
        if i>= 10:
            break
# 


if __name__ == "__main__":
    main()




    # # dataset ids: use same val_set_ids as training
    # train_set_ids = ['PT110', 'ED3', 'PT112', 'PT108', 'PT157', 'PT119', 'PT107.4','PT122', 'PT118', 'PT111', 'ED1', 'PT106', 'PT124', 'PT120', 'ED2','PT113', 'PT121', 'PT105']
    # train_set = GroupedVideoDataset(train_set_ids,labels_df, transform=val_transforms)
    # train_loader = DataLoader(train_set,batch_size=cfg["batch_size"],shuffle=True,
    #                           num_workers=cfg["num_workers"],pin_memory=True,drop_last=False,)
    
    # val_set_ids = ['PT114', 'PT115', 'PT158', 'PT123','PT117', 'PT116', 'PT109']

    # val_set = GroupedVideoDataset(val_set_ids, labels_df, transform=val_transforms)
    # val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False,
    #                         num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)