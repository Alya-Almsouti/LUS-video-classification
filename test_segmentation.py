# test_masks.py
import os
from pathlib import Path
from datetime import datetime

import torch
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as T
from torchvision.transforms.functional import to_pil_image
import pandas as pd
import numpy as np
from timm.data.transforms import str_to_pil_interp
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
import segmentation_models_pytorch as smp
from torchvision.utils import make_grid
from video_datasets.mask_dataset import GroupedVideoDataset
from utils import set_seed, count_trainable_params
from PIL import ImageDraw, ImageFont
# --- minimal config (reuse values from your training script) ---
CFG = {
    "labels_dir": "/home/alyaalmsouti/VideoWise/video_datasets/non_empty_masks.csv",
    "frames_root": "/home/alyaalmsouti/lungus_dataset/Lung_Database_Frames",
    "img_size": 224,
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "batch_size": 32,
    "num_workers": 2,
    "backbone": "resnet18",
    "state_dict_path": "/home/alyaalmsouti/VideoWise/checkpoints/best.pt",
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
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)
    return model

def main():
    cfg = CFG
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    print("device:", device)

    labels_df = pd.read_csv(cfg["labels_dir"])

    # dataset ids: use same val_set_ids as training
    train_set_ids = ['PT110', 'ED3', 'PT112', 'PT108', 'PT157', 'PT119', 'PT107.4','PT122', 'PT118', 'PT111', 'ED1', 'PT106', 'PT124', 'PT120', 'ED2','PT113', 'PT121', 'PT105']
    train_set = GroupedVideoDataset(train_set_ids,labels_df, transform=val_transforms)
    train_loader = DataLoader(train_set,batch_size=cfg["batch_size"],shuffle=True,
                              num_workers=cfg["num_workers"],pin_memory=True,drop_last=False,)
    
    val_set_ids = ['PT114', 'PT115', 'PT158', 'PT123','PT117', 'PT116', 'PT109']

    val_set = GroupedVideoDataset(val_set_ids, labels_df, transform=val_transforms)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=True, drop_last=False)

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

    out_dir = Path(cfg["save_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = out_dir / "masks"
    pred_dir.mkdir(parents=True, exist_ok=True)

    records = []
    idx_global = 0

    with torch.no_grad():
        for i, batch in enumerate(val_loader):
            # assume dataset returns (images, masks) as in training
            images = batch[0].to(device, non_blocking=True)  # [B,3,H,W]
            masks = batch[1].to(device, non_blocking=True)   # [B,1,H,W]
            masks_path = batch[2]

            logits = model(images)                           # [B,1,H,W]
            probs = torch.sigmoid(logits)
            preds = (probs > cfg["threshold"]).float()      # binary masks

            # compute dice per sample
            dices = dice_score(preds, masks)

            B = images.size(0)
            for i in range(B):
                pred_mask = preds[i]        # [1,H,W]
                target_mask = masks[i]     # [1,H,W]
                mask_path = masks_path[i]
                dice = float(dices[i])

                # save predicted mask as PNG (0/255)
                img = denormalize(images[i].cpu()).clamp(0,1)
                gt_mask = masks[i].cpu()        # [1,H,W]
                pred_mask = preds[i].cpu()      # [1,H,W]

                gt_overlay = overlay_mask(img, gt_mask, alpha=0.4, color="green")
                pred_overlay = overlay_mask(img, pred_mask, alpha=0.4, color="red")

                grid = make_grid([gt_overlay, pred_overlay], nrow=2)
                out = to_pil_image(grid)


                draw = ImageDraw.Draw(out)

                W, H = out.size
                panel_w = W // 2
                text_y = 5

                # Optional: load a font (fallback to default)
                try:
                    font = ImageFont.truetype("DejaVuSans.ttf", size=18)
                except:
                    font = ImageFont.load_default()

                draw.text((panel_w // 2 - 40, text_y), "Ground Truth", fill="white", font=font)
                draw.text((panel_w + panel_w // 2 - 35, text_y), "Prediction", fill="white", font=font)


                fname = f"vis_{idx_global:06d}.png"
                out.save(str(pred_dir / fname))

                records.append({
                    "index": idx_global,
                    "pred_filename": fname,
                    "target_filename": mask_path,
                    "dice": dice,
                })
                idx_global += 1
            if i>10:
                break

    df = pd.DataFrame(records)
    csv_path = out_dir / f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(csv_path, index=False)
    mean_dice = df["dice"].mean()
    print(f"Saved {len(df)} predictions to {pred_dir}")
    print(f"Per-sample CSV: {csv_path}")
    print(f"Mean Dice: {mean_dice:.4f}")

if __name__ == "__main__":
    main()
