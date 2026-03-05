import argparse
from pathlib import Path
import os

import torch
import numpy as np
import pandas as pd
from PIL import Image

import torchvision.transforms.v2 as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp

from transformers import Sam3TrackerProcessor, Sam3TrackerModel
from peft import PeftModel

dataset_root_dir = "/home/alyaalmsouti/lungus_dataset/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--img_size", type=int, default=224)   # only for saving overlays; SAM3 runs at original res
    ap.add_argument("--thr", type=float, default=0.5)

    # model
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--adapter", default="best_adapter", choices=["best_adapter", "last_adapter"])

    # data
    ap.add_argument("--mask_paths_csv_path",
                    default=f"{dataset_root_dir}masks_stuff/all_masks_with_clean_marked_with_inferenced_masks.csv")
    ap.add_argument("--splits_csv",
                    default=f"{dataset_root_dir}removed_healthy_from_unhealthy_new/5_fold/4_Classes/splits.csv")

    args = ap.parse_args()
    args.exp_name = 'unet_sam3_20260220_074752'
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # ======== SAME DATA LOADING ========
    mask_paths_df = pd.read_csv(args.mask_paths_csv_path)
    mask_paths_df = mask_paths_df[mask_paths_df["valid"]]

    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(
        "/data/nvme1/alyaalmsouti/Lung_Database_Point",
        f"{dataset_root_dir}/Lung_Database_Frames",
        regex=False,
    )
    mask_paths_df["mask_path"] = mask_paths_df["mask_path"].str.replace(r"/z(\d+)/", r"/Z\1/", regex=True)

    mask_paths_df["mask_number"] = (
        mask_paths_df["mask_path"].str.split("/").str[-1].str.split(".").str[0].astype(int)
    )
    mask_paths_df["patient"] = mask_paths_df["patient_zone_id"].astype(str).str.split("_").str[:-1].str.join("_")
    patients = mask_paths_df["patient"].unique()

    splits_csv = pd.read_csv(args.splits_csv)
    all_val_set_ids = splits_csv[splits_csv["split"] == args.fold]["Patient_ID"].tolist()
    val_set_ids = [idd for idd in all_val_set_ids if idd in patients]

    # ======== LOAD SAM3 + ADAPTER (replaces old model loading) ========
    adapter_dir = f"/home/alyaalmsouti/VideoWise/checkpoints/{args.exp_name}/fold_{args.fold}/{args.adapter}"
    base = Sam3TrackerModel.from_pretrained("facebook/sam3").to(device).eval()
    model = PeftModel.from_pretrained(base, adapter_dir).to(device).eval()
    processor = Sam3TrackerProcessor.from_pretrained("facebook/sam3")

    # ======== OUTPUT ========
    out_dir = Path(f"predictions2/{args.exp_name}/fold_{args.fold}")
    (out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    # ======== INFERENCE ========
    with torch.no_grad():
        for index, r in enumerate(mask_paths_df.itertuples(index=False)):
            if index % 50 != 0:
                continue
            if r.patient not in val_set_ids:
                continue

            pid = r.patient_zone_id
            mask_path = r.mask_path
            mask_num = int(os.path.basename(mask_path).split(".")[0])
            frame_path = os.path.join(os.path.dirname(os.path.dirname(mask_path)), f"frame_{mask_num-1}.jpg")

            img0 = Image.open(frame_path).convert("RGB")

            # use one center point prompt (minimal; replace if you want your dataset points)
            w, h = img0.size
            input_points = [[[[w / 2, h / 2]]]]
            input_labels = [[[1]]]

            inputs = processor(
                images=[img0],
                input_points=input_points,
                input_labels=input_labels,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs, multimask_output=False)

            # logits at SAM3 output resolution, then post-process to original image size
            all_masks = processor.post_process_masks(outputs.pred_masks.cpu(), (224, 224))
            pred_bin = (all_masks[0][0].numpy() > 0).astype(np.uint8) * 255

            # make sure it's 2D
            pred_bin = np.squeeze(pred_bin)          # removes (1,1,...) dims
            if pred_bin.ndim != 2:
                raise ValueError(f"Unexpected pred_bin shape: {pred_bin.shape}")
            # pred_bin = (all_masks[0][0].numpy() > 0).astype(np.uint8) * 255  # [H,W] in original size

            stem = Path(frame_path).stem
            Image.fromarray(pred_bin).save(out_dir / "masks" / f"{stem}_mask.png")

            # ----- diff overlay vs GT (TP green / FP red / FN blue) -----
            (out_dir / "overlays" / pid).mkdir(parents=True, exist_ok=True)

            gt0 = Image.open(mask_path).convert("L").resize(img0.size, Image.NEAREST)
            gt = (np.array(gt0) > 0)
            pred = (pred_bin > 0)

            tp = pred & gt
            fp = pred & (~gt)
            fn = (~pred) & gt

            base_np = np.array(img0).astype(np.float32)
            overlay = base_np.copy()
            overlay[tp] = 0.6 * overlay[tp] + 0.4 * np.array([0, 255, 0], dtype=np.float32)
            overlay[fp] = 0.6 * overlay[fp] + 0.4 * np.array([255, 0, 0], dtype=np.float32)
            overlay[fn] = 0.6 * overlay[fn] + 0.4 * np.array([0, 0, 255], dtype=np.float32)
            overlay = np.clip(overlay, 0, 255).astype(np.uint8)

            Image.fromarray(overlay).save(out_dir / "overlays" / pid / f"{stem}_diff_overlay.png")

            print("Done.", pid, "->", out_dir)


if __name__ == "__main__":
    main()