from dataset import GroupedVideoDataset, collate_videos
from models.model_vit import ResnsetVideoWise
import torch
from typing import Dict, Any
from torchinfo import summary
from dataset import GroupedVideoDataset, collate_videos
from torchvision import transforms as T
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.transforms import str_to_pil_interp
from torch.utils.data import DataLoader
import os
cfg: Dict[str, Any] = {
    # data
    "dataset_name": "ClassLabels",
    "dataset_root": "/l/users/alya.almsouti/Ultrasound/ClassLabels",
    "img_size": 224,
    "num_classes": 5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "freeze_backbone": False,

    "embedding_dim": 256,
    "nhead": 4,
    "num_layers": 2,    
    "dim_feedforward": 256,
    "dropout": 0.1,
    "state_dict_path": '/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth',
}
def get_transforms(img_size: int):
    return T.Compose([
        T.Resize((img_size, img_size), interpolation=str_to_pil_interp("bicubic")),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])
tfm = get_transforms(cfg["img_size"])
train_set = GroupedVideoDataset(os.path.join(cfg["dataset_root"], "train"), transform=tfm)
train_loader = DataLoader(
        train_set,
        batch_size=1,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_videos,
        pin_memory=True,
        drop_last=False,
    )
print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
print(f"Cached:    {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
model = ResnsetVideoWise(
        state_dict_path=cfg["state_dict_path"],
        embedding_dim=cfg["embedding_dim"],
        num_classes=cfg["num_classes"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        freeze_image_encoder = cfg["freeze_backbone"]
)

model.to("cuda")
print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
print(f"Cached:    {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
for i, batch in enumerate(train_loader):
    x = batch[0].to("cuda")
    attn = batch[3].to("cuda")
    model(x, attn)
    print(f"Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")
    print(f"Cached:    {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
    if (i >= 10):
        break




