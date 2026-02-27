import math
import warnings
from functools import partial

import torch
import torch.nn as nn
import torchvision.models as models
import timm

from models.image_encoder.hico_image_encoder import ResNetUSCL
from models.usfm_image_encoder.vision_transformer import VisionTransformer
from models.usfm_image_encoder.load_pretrained import load_pretrained

warnings.simplefilter("error", FutureWarning)

_USFM_EMB_DIM = 768
_VIT_SMALL_EMB_DIM = 384
_VIT_TINY_EMB_DIM = 192


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embedding_dim: int, max_len: int = 150):
        super().__init__()
        pe = torch.zeros(max_len, embedding_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.pe = nn.Parameter(pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)


class BaselineRadon(nn.Module):
    def __init__(
        self,
        backbone: str = "hico",
        video_aggregator: str = "transformer",
        num_classes: int = 4,
        embedding_dim: int = 512,
        radon_type: int = 1,
        join_after_transformer: bool = False,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.backbone = backbone
        self.video_aggregator = video_aggregator
        self.radon_type = radon_type
        self.join_after_transformer = join_after_transformer

        # === IMAGE ENCODER ==============================
        self._init_image_encoder()

        if self.backbone in ["usfm"]:
            self.projection_layer = nn.Linear(_USFM_EMB_DIM, embedding_dim)
        elif self.backbone in ["hico", "resnet18"]:
            self.projection_layer = nn.Linear(embedding_dim, embedding_dim)
        elif self.backbone in ["vit_small"]:
            self.projection_layer = nn.Linear(_VIT_SMALL_EMB_DIM, embedding_dim)
        elif self.backbone in ["vit_tiny"]:
            self.projection_layer = nn.Linear(_VIT_TINY_EMB_DIM, embedding_dim)
        else:
            raise ValueError(f"Unknown backbone: {self.backbone}")

        # === RADON ENCODER ==============================
        if self.radon_type == 1:
            self.radon_in, self.radon_hidden, self.radon_out = 10, 32, 16
        else:
            self.radon_in, self.radon_hidden, self.radon_out = 101, 128, 64

        self.radon_mlp = nn.Sequential(
            nn.Linear(self.radon_in, self.radon_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.radon_hidden, self.radon_out),
        )

        # freeze backbone
        for p in self.image_encoder.parameters():
            p.requires_grad = False

        # === VIDEO AGGREGATOR & HEAD ====================
        if self.video_aggregator == "transformer":
            num_layers, nhead, dim_feedforward, dropout = 2, 4, 1024, 0.3

            def make_enc(d):
                layer = nn.TransformerEncoderLayer(
                    d_model=d,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True,
                    activation="gelu",
                )
                return nn.TransformerEncoder(layer, num_layers=num_layers)

            if not self.join_after_transformer:
                self.token_dim = embedding_dim + self.radon_out
                self.posenc = SinusoidalPositionalEncoding(self.token_dim)
                self.transformer = make_enc(self.token_dim)
                self.cls_token = nn.Parameter(torch.zeros(1, 1, self.token_dim))
                self.norm = nn.LayerNorm(self.token_dim * 2)
                self.head = nn.Linear(self.token_dim * 2, num_classes)
            else:
                self.frame_dim = embedding_dim
                self.radon_dim = self.radon_out

                self.posenc_frame = SinusoidalPositionalEncoding(self.frame_dim)
                self.posenc_radon = SinusoidalPositionalEncoding(self.radon_dim)

                self.transformer_frame = make_enc(self.frame_dim)
                self.transformer_radon = make_enc(self.radon_dim)

                self.cls_frame = nn.Parameter(torch.zeros(1, 1, self.frame_dim))
                self.cls_radon = nn.Parameter(torch.zeros(1, 1, self.radon_dim))

                out_dim = 2 * self.frame_dim + 2 * self.radon_dim
                self.norm = nn.LayerNorm(out_dim)
                self.head = nn.Linear(out_dim, num_classes)

        else:
            raise ValueError(f"Video Aggregator method is not defined: {self.video_aggregator}")

    def _init_image_encoder(self, state_dict_path=None):
        if self.backbone == "vit_small":
            self.image_encoder = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0)

        print("Loaded Baseline model with backbone:", self.backbone)

    def enable_partial_fituning(self):
        if self.backbone == "usfm":
            for name, module in self.image_encoder.blocks.named_children():
                if int(name) >= 8:
                    for p in module.parameters():
                        p.requires_grad = True
        elif self.backbone == "hico":
            for name, module in self.image_encoder.named_children():
                if name in ["l4", "l5", "lf", "linear"]:
                    for p in module.parameters():
                        p.requires_grad = True
        else:
            for p in self.image_encoder.parameters():
                p.requires_grad = True

    def _make_kpm(self, attn_mask: torch.Tensor, device) -> torch.Tensor:
        # attn_mask: (B,T) 1=valid, 0=pad  -> key_padding_mask True=pad
        kpm = (attn_mask == 0)
        cls_pad = torch.zeros(attn_mask.size(0), 1, dtype=torch.bool, device=device)
        return torch.cat([cls_pad, kpm], dim=1)

    def forward(self, x, attn_mask=None, radon_vals=None):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        frame_emb = self.image_encoder(x)
        frame_emb = self.projection_layer(frame_emb).view(B, T, -1)   # (B,T,emb)
        radon_emb = self.radon_mlp(radon_vals)                        # (B,T,radon_out))
        if self.video_aggregator == "transformer":
            if not self.join_after_transformer:
                tokens = torch.cat([frame_emb, radon_emb], dim=-1)     # (B,T,token_dim)
                z = self.posenc(tokens)
                z = torch.cat([self.cls_token.expand(B, 1, -1), z], dim=1)

                kpm = self._make_kpm(attn_mask, attn_mask.device)
                z = self.transformer(z, src_key_padding_mask=kpm)

                vid_emb = torch.cat([z[:, 0], z[:, 1:].mean(dim=1)], dim=-1)
                return self.head(self.norm(vid_emb))

            # --- join_after_transformer=True ---
            zf = self.posenc_frame(frame_emb)
            zr = self.posenc_radon(radon_emb)

            zf = torch.cat([self.cls_frame.expand(B, 1, -1), zf], dim=1)
            zr = torch.cat([self.cls_radon.expand(B, 1, -1), zr], dim=1)

            kpm = self._make_kpm(attn_mask, attn_mask.device)

            zf = self.transformer_frame(zf, src_key_padding_mask=kpm)  # (B,T+1,frame_dim)
            zr = self.transformer_radon(zr, src_key_padding_mask=kpm)  # (B,T+1,radon_dim)

            vf = torch.cat([zf[:, 0], zf[:, 1:].mean(dim=1)], dim=-1)  # (B,2*frame_dim)
            vr = torch.cat([zr[:, 0], zr[:, 1:].mean(dim=1)], dim=-1)  # (B,2*radon_dim)

            vid_emb = torch.cat([vf, vr], dim=-1)
            return self.head(self.norm(vid_emb))

        tokens = torch.cat([frame_emb, radon_emb], dim=-1)             # used by pooling modes

        raise ValueError(f"Unknown video_aggregator: {self.video_aggregator}")