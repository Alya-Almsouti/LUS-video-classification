import torch.nn as nn
import torchvision.models as models
import torch
from models.image_encoder.hico_image_encoder import ResNetUSCL
from models.usfm_image_encoder.vision_transformer import VisionTransformer
from models.usfm_image_encoder.load_pretrained import load_pretrained
from functools import partial
import timm
import math
import warnings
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
            torch.arange(0, embedding_dim, 2, dtype=torch.float32) *
            (-math.log(10000.0) / embedding_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.pe = nn.Parameter(pe) 
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, D)
        returns: (B, T, D) with learned positions added
        """
        T = x.size(1)
        return x + self.pe[:T].unsqueeze(0)   # (1, T, D)


class Baseline(nn.Module):
    def __init__(self, backbone='hico', video_aggregator = 'transformer', num_classes = 4, embedding_dim=512, hierarchical=False):
        super(Baseline, self).__init__()

        self.embedding_dim = embedding_dim

        self.backbone=backbone
        self.video_aggregator=video_aggregator

        self.hierarchical = hierarchical is not None

        # === IMAGE ENCODER ==============================
        self._init_image_encoder()

        if self.backbone in ['usfm']:
            self.projection_layer = nn.Linear(_USFM_EMB_DIM, embedding_dim)
        elif self.backbone in ['hico', 'resnet18']:
            self.projection_layer = nn.Linear(embedding_dim, embedding_dim)
        elif self.backbone in ['vit_small']:
            self.projection_layer = nn.Linear(_VIT_SMALL_EMB_DIM, embedding_dim)
        elif self.backbone in ['vit_tiny']:
            self.projection_layer = nn.Linear(_VIT_TINY_EMB_DIM, embedding_dim)

        # freeze backbone to linear probe in the first few layers
        for p in self.image_encoder.parameters():
            p.requires_grad = False
            
        if self.video_aggregator == 'transformer':

            # transformer realted variables
            num_layers, nhead, dim_feedforward, dropout = 2, 4, 1024, 0.3
            self.posenc = SinusoidalPositionalEncoding(embedding_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim, nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

            if self.hierarchical:
                self.cls_token = nn.Parameter(torch.zeros(1, 2, embedding_dim))
                self.head_binary = nn.Linear(embedding_dim*2, 2)   # healthy vs unhealthy
                self.head_subtype = nn.Linear(embedding_dim*2, 3)  # blines, consolidations, blines+consolidations
                self.norm = nn.LayerNorm(embedding_dim*2)
            else:
                self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
                self.norm = nn.LayerNorm(embedding_dim*2)
                self.head = nn.Linear(embedding_dim*2, num_classes)
        elif self.video_aggregator == 'mean_pooling':
            self.head = nn.Linear(self.embedding_dim, num_classes)
        elif self.video_aggregator == 'weighted_pooling':
            self.attention = nn.Linear(embedding_dim, 1)
            self.head = nn.Linear(embedding_dim, num_classes)
        elif self.video_aggregator == 'majority_vote':
            self.head = nn.Linear(embedding_dim, num_classes)
        else:
            print("Video Aggregator method is not defined")


    def _init_image_encoder(self, state_dict_path = None):

        if self.backbone == 'usfm':
            self.image_encoder=VisionTransformer(norm_layer=partial(nn.LayerNorm, eps=1e-6))
            if not state_dict_path:
                state_dict_path = '/l/users/alya.almsouti/checkpoints/usfm/USFM_latest.pth'
            load_pretrained(state_dict_path, self.image_encoder)

        
        elif self.backbone == 'hico':
            self.image_encoder = ResNetUSCL(self.embedding_dim)
            if not state_dict_path:
                state_dict_path = "/l/users/alya.almsouti/checkpoints/hico/best_model.pth"
            state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
            new_dict = {k: state_dict[k] for k in list(state_dict.keys())
                        if not (k.startswith('l') or k.startswith('fc'))} 
            model_dict = self.image_encoder.state_dict()
            model_dict.update(new_dict)
            self.image_encoder.load_state_dict(model_dict)
        
        elif self.backbone == 'resnet18':
            self.image_encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.image_encoder.fc = nn.Identity()

        elif self.backbone == 'vit_small':
            self.image_encoder = timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=0)
        elif self.backbone == 'vit_tiny':
            self.image_encoder = timm.create_model("vit_tiny_patch16_224",pretrained=True,num_classes=0)


        print('Loaded Baseline model with backbone: ', self.backbone)
    
    def enable_partial_fituning(self):
        """Partially unfreeze the image ecoder"""
        if self.backbone == 'usfm':
            for name, module in self.image_encoder.blocks.named_children():
                if int(name) >= 8:
                    for p in module.parameters():
                        p.requires_grad = True
        elif self.backbone == 'hico':
            for name, module in self.image_encoder.named_children():
                if name in ['l4', 'l5', 'lf', 'linear']:
                    for p in module.parameters():
                        p.requires_grad = True
        else:
            for p in self.image_encoder.parameters():
                p.requires_grad = True

    def forward(self, x, attn_mask = None):
        """
        x: (B, T, C, H, W) or x:(B, C, H, W) if video_aggregator is majority_vote
        attn_mask: (B, T) with 1=valid, 0=pad
        """
        if self.video_aggregator == 'majority_vote':
            B, C, H, W = x.shape

        else:
            B, T, C, H, W = x.shape
            x = x.view(B * T, C, H, W)

        # Encode frames
        frame_emb = self.image_encoder(x)

        # if self.backbone in ["usfm" , 'hico']:
        frame_emb = self.projection_layer(frame_emb)

        if self.video_aggregator == "transformer":
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, D)
            z = self.posenc(frame_emb)  # (B, T, D)

            if self.hierarchical:
                cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 2, D)
                z = torch.cat([cls_tokens, z], dim=1)        # (B, T+2, D)

                key_padding_mask = (attn_mask == 0)  # (B, T), True = pad
                cls_pad = torch.zeros(B, 2, dtype=torch.bool, device=attn_mask.device)
                key_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1)  # (B, T+2)

                z = self.transformer(z, src_key_padding_mask=key_padding_mask)    # (B, T+2, D)

                # split out the CLS embeddings
                cls_binary = z[:, 0, :]     # (B, D)
                cls_subtype = z[:, 1, :]    # (B, D)
                frame_tokens = z[:, 2:, :]  # (B, T, D),

                base_repr = frame_tokens.mean(dim=1)  # (B, D)
                emb_binary = self.norm(torch.cat([cls_binary, base_repr], dim=-1))
                emb_subtype = self.norm(torch.cat([cls_subtype, base_repr], dim=-1))

                logits_binary = self.head_binary(emb_binary)     # (B, 2)
                logits_subtype = self.head_subtype(emb_subtype)  # (B, 3)
                return logits_binary, logits_subtype
            
            cls = self.cls_token.expand(B, 1, -1)  # (B, 1, D)
            z = torch.cat([cls, z], dim=1)         # (B, T+1, D)

            key_padding_mask = (attn_mask == 0)    # (B, T) True=pad
            cls_pad = torch.zeros(B, 1, dtype=torch.bool, device=attn_mask.device)
            key_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1)  # (B, T+1)

            z = self.transformer(z, src_key_padding_mask=key_padding_mask)    # (B, T+1, D)

            vid_emb = torch.cat([z[:, 0], z[:, 1:].mean(dim=1)], dim=-1)
            vid_emb = self.norm(vid_emb)
            return self.head(vid_emb)

        if self.video_aggregator == "mean_pooling":
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, D)
            vid_emb = frame_emb.mean(dim=1)
            return self.head(vid_emb)

        if self.video_aggregator == "weighted_pooling":
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, D)
            # attention scores per frame
            attn_logits = self.attention(frame_emb).squeeze(-1)  # (B, T)

            # mask out padded frames
            padding_mask = (attn_mask == 0)                      # (B, T)
            attn_logits = attn_logits.masked_fill(padding_mask, float("-inf"))

            w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)  # (B, T, 1)
            vid_emb = (w * frame_emb).sum(dim=1)                 # (B, D)
            return self.head(vid_emb)

        if self.video_aggregator == "majority_vote":
            return self.head(frame_emb)  # (B, num_classes)

        raise ValueError(f"Unknown video_aggregator: {self.video_aggregator}")




if __name__ == '__main__':
    B, T, C, H, W = 4, 150, 3, 224, 224
    x = torch.randn(B, T, C, H, W).cuda()
    for backbone in ['hico', 'usfm', 'resnet18', 'vit_small']:

        model = Baseline(
            backbone=backbone,
            video_aggregator='transformer',
        ).cuda()
        attn_mask = torch.ones(B, T, dtype=torch.long).cuda()
        out = model(x, attn_mask)
        print(out.shape)

    
    # for name, module in model.image_encoder.named_children():
    #     num_params = sum(p.numel() for p in module.parameters())
    # #     if name == 'blocks':
    # #         for name2, module2 in model.image_encoder.blocks.named_children():
    # #             num_params = sum(p.numel() for p in module2.parameters())

    #     print(name)
    #     print(f"Number of parameters in this layer: {num_params}")
    # # print(model)
    # # Count parameters
    # img_params = sum(p.numel() for p in model.image_encoder.parameters())
    # # trans_params = sum(p.numel() for p in model.transformer.parameters())
    # total_params = sum(p.numel() for p in model.parameters())

    # # print(f"Image Encoder Params: {img_params/1e6:.2f}M")
    # # print(f"Transformer Params:   {trans_params/1e6:.2f}M")
    # # print(f"Total Params:         {total_params/1e6:.2f}M")  

    # total_params = sum(p.numel() for p in model.parameters())
    # trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # non_trainable_params = total_params - trainable_params

    # print(f"Total Params:          {total_params/1e6:.2f}M")
    # print(f"Trainable Params:      {trainable_params/1e6:.2f}M")
    # print(f"Non-Trainable Params:  {non_trainable_params/1e6:.2f}M") 

    
