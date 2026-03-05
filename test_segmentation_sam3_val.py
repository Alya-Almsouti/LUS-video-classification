import os, json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd
import segmentation_models_pytorch as smp
from transformers import Sam3TrackerProcessor, Sam3TrackerModel
from peft import LoraConfig, get_peft_model, PeftModel

import torchvision.transforms.v2 as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from video_datasets.mask_dataset import FrameMaskDataset, collate_fn

# ------------------
# Config (edit only these)
# ------------------
CFG = {
    "videos_used": "only_annotated",
    "mask_paths_csv": "/home/alyaalmsouti/lungus_dataset/masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv",
    "splits_dir": "/home/alyaalmsouti/lungus_dataset/removed_healthy_from_unhealthy_new/5_fold/4_Classes/splits.csv",
    "frames_root": "/home/alyaalmsouti/lungus_dataset/Lung_Database_Frames",
    "img_size": 224,
    "batch_size": 2,
    "num_workers": 2,
    "device": "cuda:0" if torch.cuda.is_available() else "cpu",
    "save_dir": "/home/alyaalmsouti/VideoWise/checkpoints",  # parent dir that contains <exp_name>/fold_k/...
    "exp_name": "unet_sam3_20260220_074752",                  # <<< set this
    "adapter_tag": "best_adapter",                           # or "last_adapter"
}

# ------------------
# Loss + Dice
# ------------------
bce_loss = torch.nn.BCEWithLogitsLoss()
dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

def loss_fn(logits, masks):
    return 0.5 * bce_loss(logits, masks) + 0.5 * dice_loss(logits, masks)

def dice_score(preds, targets, eps=1e-7):
    preds = preds.view(preds.size(0), -1)
    targets = targets.view(targets.size(0), -1)
    inter = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    return ((2 * inter + eps) / (union + eps)).mean()

# ------------------
# Validation (center point)
# ------------------
@torch.no_grad()
def validate_center_points(model, processor, loader, device):
    model.eval()
    tot_loss, tot_dice, n = 0.0, 0.0, 0

    for batch in tqdm(loader, desc="Val", leave=False):
        images = batch[0]                       # [B,3,H,W]
        masks  = batch[1].to(device)            # [B,1,H,W] (or similar)

        B, _, H, W = images.shape
        cx, cy = W / 2.0, H / 2.0

        input_points = [[[ [cx, cy] ]] for _ in range(B)]  # [[[[x,y]]], ...]
        input_labels = [[[1]] for _ in range(B)]   # [[[1]],   ...]

        inputs = processor(
            images=images,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt",
        ).to(device)

        outputs = model(**inputs, multimask_output=False)

        pred_logits = outputs.pred_masks[:, 0, 0].unsqueeze(1)  # [B,1,h,w]
        gt = F.interpolate(masks.float(), size=pred_logits.shape[-2:], mode="nearest")

        l = loss_fn(pred_logits, gt)

        # binary masks at original size (processor helper)
        all_masks = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])
        pred_bin = torch.stack([m[0] for m in all_masks], dim=0).unsqueeze(1).float()  # [B,1,H,W]

        d = dice_score(pred_bin, masks.detach().float().cpu()).item()

        bs = B
        tot_loss += l.item() * bs
        tot_dice += d * bs
        n += bs

    return {"loss": tot_loss / n, "dice": tot_dice / n}

# ------------------
# Main: val-only across folds
# ------------------
def main():
    device = torch.device(CFG["device"])

    val_tfms = T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((CFG["img_size"], CFG["img_size"]), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=torch.tensor(IMAGENET_DEFAULT_MEAN), std=torch.tensor(IMAGENET_DEFAULT_STD)),
    ])

    mask_paths_df = pd.read_csv(CFG["mask_paths_csv"])
    if CFG["videos_used"] == "only_annotated":
        mask_paths_df = mask_paths_df[mask_paths_df["annotator"] != -1]
    mask_paths_df = mask_paths_df[mask_paths_df["valid"]]

    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point",
        CFG["frames_root"],
        regex=False,
    )
    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(r"/z(\d+)/", r"/Z\1/", regex=True)

    mask_paths_df["patient"] = mask_paths_df["patient_zone_id"].astype(str).str.split("_").str[0]
    patients = set(mask_paths_df["patient"].unique())

    splits_csv = pd.read_csv(CFG["splits_dir"])
    folds = len(splits_csv["split"].unique())

    fold_metrics = {}

    for fold in range(folds):
        all_val_ids = splits_csv[splits_csv["split"] == fold]["Patient_ID"].tolist()
        val_ids = [pid for pid in all_val_ids if pid in patients]

        val_set = FrameMaskDataset(val_ids, mask_paths_df, transform=val_tfms, get_points=True)
        val_loader = DataLoader(
            val_set,
            batch_size=CFG["batch_size"],
            shuffle=False,
            num_workers=CFG["num_workers"],
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_fn,
        )

        # base = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device)
        # base = get_peft_model(base, LoraConfig(r=4, lora_alpha=16, target_modules=["q_proj", "v_proj"]))

        # adapter_path = os.path.join(CFG["save_dir"], CFG["exp_name"], f"fold_{fold}", CFG["adapter_tag"])
        # model = PeftModel.from_pretrained(base, adapter_path).to(device)
        base = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device)

        adapter_path = os.path.join(CFG["save_dir"], CFG["exp_name"], f"fold_{fold}", CFG["adapter_tag"])
        model = PeftModel.from_pretrained(base, adapter_path).to(device)
        model.eval()
        processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")

        m = validate_center_points(model, processor, val_loader, device)
        fold_metrics[f"fold_{fold}"] = m
        print(f"fold {fold}: loss={m['loss']:.4f} dice={m['dice']:.4f}")

    # aggregate
    avg_loss = sum(v["loss"] for v in fold_metrics.values()) / len(fold_metrics)
    avg_dice = sum(v["dice"] for v in fold_metrics.values()) / len(fold_metrics)
    fold_metrics["avg"] = {"loss": avg_loss, "dice": avg_dice}
    print(f"\nAVG: loss={avg_loss:.4f} dice={avg_dice:.4f}")

    out_path = os.path.join(CFG["save_dir"], CFG["exp_name"], f"val_center_points_{CFG['adapter_tag']}.json")
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(fold_metrics, f, indent=2)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()