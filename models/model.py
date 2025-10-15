import torch
import torch.nn as nn
from torchvision import models 
from models.image_encoder.hico_image_encoder import ResNetUSCL


class Hico1DCNN(nn.Module):
    def __init__(self, embedding_dim=256, num_classes=5, freeze_image_encoder=False, backbone='hico'):
        super(Hico1DCNN, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.freeze_image_encoder = freeze_image_encoder
        self.backbone = backbone
        self._init_image_encoder()

        # temporal conv over frames (L = num_frames), channels = embedding_dim
        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(self.embedding_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),

            nn.Conv1d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(128),

            nn.AdaptiveMaxPool1d(1)  # -> (B, 128, 1)
        )

        self.classifier = nn.Linear(128, self.num_classes)
        if self.freeze_image_encoder:
                for p in self.image_encoder.parameters():
                    p.requires_grad = False
    def _init_image_encoder(self):
        if self.backbone == 'hico':
            self.image_encoder = ResNetUSCL(self.embedding_dim)
            state_dict_path = "/home/alya.almsouti/Desktop/Thesis/HiCo/checkpoints/HiCo/checkpoint_1/best_model.pth"
            state_dict = torch.load(state_dict_path, map_location="cpu")
            new_dict = {
                k: v for k, v in state_dict.items()
                if not (k.startswith('l') or k.startswith('fc'))
            }
            model_dict = self.image_encoder.state_dict()
            model_dict.update({k: v for k, v in new_dict.items() if k in model_dict})
            self.image_encoder.load_state_dict(model_dict, strict=False)
        elif self.backbone == 'resnet50':
            self.image_encoder = models.resnet50(weights=None)  
            self.image_encoder.fc = nn.Identity()
            weights_path = '/home/alya.almsouti/Desktop/Thesis/USFM/logs/finetune/Cls/class_labels_less/vit/USFM/resnet_backbone/outputs/best_ckpt.pth'
            state_dict = torch.load(weights_path, map_location="cpu")
            if isinstance(state_dict, dict) and all(isinstance(k, str) for k in state_dict.keys()):
                state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
            missing, unexpected = self.image_encoder.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                print(f"[resnet50_features] missing={len(missing)} unexpected={len(unexpected)}")

        
    def forward(self, x, attn_mask=None):
        B, T = x.size(0), x.size(1)
        x_flat = x.reshape(-1, x.size(2), x.size(3), x.size(4))  # (B*T, C, H, W)

        if self.freeze_image_encoder:
            with torch.no_grad():
                frame_embeddings = self.image_encoder(x_flat)  # (B*T, D)
        else:
            frame_embeddings = self.image_encoder(x_flat)      # (B*T, D)

        frame_embeddings = frame_embeddings.view(B, T, -1)      # (B, T, D)

        # Apply optional attention mask over time (zero-out invalid frames)
        if attn_mask is not None:
            # attn_mask: (B, T) -> (B, T, 1)
            if attn_mask.dtype != frame_embeddings.dtype:
                attn_mask = attn_mask.to(frame_embeddings.dtype)
            attn_mask = attn_mask.unsqueeze(-1)                 # (B, T, 1)
            frame_embeddings = frame_embeddings * attn_mask     # zero invalid frames

        # Prepare for temporal Conv1d: (B, D, T)
        feats_time = frame_embeddings.transpose(1, 2)
        pooled = self.temporal_cnn(feats_time).squeeze(-1)      # (B, 128)

        logits = self.classifier(pooled)                        # (B, num_classes)
        return logits
