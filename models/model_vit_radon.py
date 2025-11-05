import torch.nn as nn
import torchvision.models as models
import torch
from models.image_encoder.hico_image_encoder import ResNetUSCL
from models.usfm_image_encoder.vision_transformer import VisionTransformer
from models.usfm_image_encoder.load_pretrained import load_pretrained
from functools import partial
# from image_encoder.hico_image_encoder import ResNetUSCL
import math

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


class HicoTransfromerRadon(nn.Module):
    def __init__(self, state_dict_path, embedding_dim=256, num_classes=5,
                 nhead=4, num_layers=4, dim_feedforward=512, dropout=0.1,
                 freeze_image_encoder=0, backbone='resnet50',
                 add_new_dropout_layer=False, p_proj=0.3, p_cat=0.5,
                 use_separate_transformer=False, radon_type=1, average_and_concat = True):
        super(HicoTransfromerRadon, self).__init__()

        self.backbone = backbone
        self.use_separate_transformer = use_separate_transformer
        self.average_and_concat=average_and_concat
        # === IMAGE ENCODER ==============================
        self._init_image_encoder(embedding_dim, state_dict_path, p_proj, p_cat)

        if backbone == 'resnet50_projected':
            self.proj = nn.Linear(2048, embedding_dim)
        if backbone == 'usfm_projected':
            self.proj = nn.Linear(768, embedding_dim)

        if backbone == 'resnet50':
            embedding_dim = 2048
            dim_feedforward = 4096
        elif backbone == 'usfm':
            embedding_dim = 768
            dim_feedforward = 1536

        self.img_dim = embedding_dim

        # === RADON ENCODER ==============================
        if radon_type == 1:
            self.radon_in,self.radon_hidden, self.radon_out = 10, 32, 16
        else:
            self.radon_in,self.radon_hidden, self.radon_out = 201, 128, 64

        self.radon_mlp = nn.Sequential(
            nn.Linear(self.radon_in, self.radon_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(self.radon_hidden, self.radon_out)
        )

        if use_separate_transformer:
            # === SEPARATE TRANSFORMER MODE ==========================
            # Image transformer
            self.img_posenc = SinusoidalPositionalEncoding(self.img_dim)
            self.img_cls_token = nn.Parameter(torch.zeros(1, 1, self.img_dim))
            img_enc_layer = nn.TransformerEncoderLayer(
                d_model=self.img_dim, nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True, activation="gelu",
            )
            self.img_transformer = nn.TransformerEncoder(img_enc_layer, num_layers=num_layers)
            self.img_norm = nn.LayerNorm(self.img_dim)

            # Radon transformer
            self.radon_posenc = SinusoidalPositionalEncoding(self.radon_out)
            self.radon_cls_token = nn.Parameter(torch.zeros(1, 1, self.radon_out))
            radon_enc_layer = nn.TransformerEncoderLayer(
                d_model=self.radon_out, nhead=max(1, nhead // 2),
                dim_feedforward=max(128, 4 * self.radon_out),
                dropout=dropout, batch_first=True, activation="gelu",
            )
            self.radon_transformer = nn.TransformerEncoder(
                radon_enc_layer, num_layers=max(1, num_layers // 2)
            )
            self.radon_norm = nn.LayerNorm(self.radon_out)

            head_in = self.img_dim + self.radon_out

        else:
            # === ORIGINAL SINGLE TRANSFORMER MODE ===================
            total_dim = embedding_dim + self.radon_out
            self.posenc = SinusoidalPositionalEncoding(total_dim)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, total_dim))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=total_dim, nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True, activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(total_dim)
            head_in = total_dim

        # === CLASSIFIER =============================================
        if add_new_dropout_layer != 0:
            self.head = nn.Sequential(nn.Dropout(p=add_new_dropout_layer),
                                      nn.Linear(head_in, num_classes))
        else:
            self.head = nn.Linear(head_in, num_classes)

        # === FREEZE ENCODER LOGIC (unchanged) =======================
        if freeze_image_encoder > 0:
            for p in self.image_encoder.parameters():
                p.requires_grad = False
            if self.backbone == 'usfm_projected':
                for p in self.image_encoder.blocks[-1].parameters():
                    p.requires_grad = True
                for p in self.image_encoder.fc_norm.parameters():
                    p.requires_grad = True
            if self.backbone == 'resnet50_projected':
                for param in self.image_encoder.layer4.parameters():
                    param.requires_grad = True
                for param in self.image_encoder.fc.parameters():
                    param.requires_grad = True
        if freeze_image_encoder == 2:
            self.linear_probe = nn.Linear(embedding_dim, embedding_dim)
            

        print(f"Initialized HicoTransformerRadon | separate={use_separate_transformer} "
              f"| img_dim={self.img_dim} | radon_out={self.radon_out}")
    def _init_image_encoder(self, embedding_dim,state_dict_path,p_proj, p_cat):
        if self.backbone == 'hico':
            self.image_encoder = ResNetUSCL(embedding_dim,p_proj, p_cat)
            if not state_dict_path:
                state_dict_path = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
            print('Loading from ', state_dict_path, '...')
            state_dict = torch.load(state_dict_path)
            new_dict = {k: state_dict[k] for k in list(state_dict.keys())
                        if not (k.startswith('l')
                                | k.startswith('fc'))}  # # discard MLP and fc
            model_dict = self.image_encoder.state_dict()
            model_dict.update(new_dict)
            self.image_encoder.load_state_dict(model_dict)

        elif self.backbone == 'resnet50' or self.backbone == 'resnet50_projected':
            self.image_encoder = models.resnet50(weights=None)  
            self.image_encoder.fc = nn.Identity()
            if not state_dict_path:
                state_dict_path = '/home/alya.almsouti/Desktop/Thesis/USFM/logs/finetune/Cls/class_labels_less/vit/USFM/resnet_backbone/outputs/best_ckpt.pth'
            state_dict = torch.load(state_dict_path, map_location="cpu")
            if isinstance(state_dict, dict) and all(isinstance(k, str) for k in state_dict.keys()):
                state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
            self.image_encoder.load_state_dict(state_dict, strict=False)

        elif self.backbone == 'usfm' or self.backbone == 'usfm_projected':
            self.image_encoder=VisionTransformer(norm_layer=partial(nn.LayerNorm, eps=1e-6))
            if not state_dict_path:
                state_dict_path = '/home/alya.almsouti/Desktop/Thesis/USFM/logs/finetune/Cls/class_labels_less/vit/USFM/linear_head/outputs/best_ckpt.pth'
            load_pretrained(state_dict_path, self.image_encoder)


        print('LOADED: ', self.backbone)

    def forward(self, x, radon_vals, attn_mask):
        """
            x: input of dimension(batch_size, num_frames, channels, height, width)
            radon_vals: (batch_size, num_frames, 201)
        """

        batch_size = x.size(0)
        num_frames = x.size(1)
        key_padding = (attn_mask == 0)
        cls_pad = torch.zeros(batch_size, 1, dtype=torch.bool, device=attn_mask.device)

        # ---  frame feature extraction ------------------------
        x = x.reshape(-1, x.size(2), x.size(3), x.size(4)) # to (batch_size * num_frames, channels, height, width)
        frame_embeddings = self.image_encoder(x)
        if self.backbone == 'resnet50_projected' or self.backbone == 'usfm_projected':
            frame_embeddings = self.proj(frame_embeddings)
        frame_embeddings = frame_embeddings.reshape(batch_size, num_frames, -1)  # (batch size,frames,embedding dim)

        # ---  radon features ----------------------------------
        radon_embeddings = self.radon_mlp(radon_vals)

        if not self.use_separate_transformer:
            # ---- ConCAT before transformers ----
            combined = torch.cat((frame_embeddings, radon_embeddings), dim=-1) # (B, T, img_dim + radon_out)
            z = self.posenc(combined)                                          # (B, T, img_dim + radon_out)
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)                     # (B, 1, img_dim + radon_out)
            z = torch.cat([cls_tokens, z], dim=1)                                      # (B, T+1, img_dim + radon_out)
            # Update key padding mask: add "valid" for CLS at front
            key_padding_mask = torch.cat([cls_pad, key_padding], dim=1)           # (B, T+1)
            # Encode with Transformer
            z = self.transformer(z, src_key_padding_mask=key_padding_mask)             # (B, T+1, img_dim + radon_out)
            vid_emb = self.norm(z[:, 0, :])                                            # (B, img_dim + radon_out)
            logits = self.head(vid_emb)                                                # (B, num_classes)
            return logits
        else:
            # ---- IMAGE STREAM ----
            zi = self.img_posenc(frame_embeddings)                               # (B, T, img_dim)
            cls_i = self.img_cls_token.expand(batch_size, -1, -1)                         # (B, 1, img_dim)
            zi = torch.cat([cls_i, zi], dim=1)                                   # (B, T+1, img_dim)
            key_padding_i = torch.cat([cls_pad, key_padding], dim=1)             # (B, T+1)
            zi = self.img_transformer(zi, src_key_padding_mask=key_padding_i)    # (B, T+1, img_dim)
            vid_emb = self.img_norm(zi[:, 0, :])                                 # (B, img_dim)

            # ---- RADON STREAM ----
            zr = self.radon_posenc(radon_embeddings)                             # (B, T, radon_out)
            cls_r = self.radon_cls_token.expand(batch_size, 1, -1)                        # (B, 1, radon_out)
            zr = torch.cat([cls_r, zr], dim=1)                                   # (B, T+1, radon_out)
            key_padding_r = torch.cat([cls_pad, key_padding], dim=1)             # (B, T+1)
            zr = self.radon_transformer(zr, src_key_padding_mask=key_padding_r)  # (B, T+1, radon_out)
            rad_emb = self.radon_norm(zr[:, 0, :])                               # (B, radon_out)

            # ---- FUSION + CLASSIFIER ----
            fused = torch.cat([vid_emb, rad_emb], dim=-1)                        # (B, img_dim + radon_out)
            logits = self.head(fused)                                            # (B, num_classes)
            return logits



# from torch.cuda.amp import GradScaler, autocast
# if __name__ == '__main__':
#     model = ResnsetVideoWise(
#         state_dict_path="/home/alya.almsouti/Desktop/Thesis/HiCo/outputs/base/best_model.pth",
#         embedding_dim=256, num_classes=5,
#         nhead=4, num_layers=2,
#         dim_feedforward=256, dropout=0.1,
#         freeze_image_encoder=False
#     )
#     # model = model.to(memory_format=torch.channels_last)
    

#     model = model.to('cuda')
#     B, T, C, H, W = 1, 1108, 3, 224, 224
#     x = torch.randn(B, T, C, H, W).cuda()
#     attn_mask = torch.ones(B, T, dtype=torch.long).cuda()


#     print("Current allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
#     print("Max allocated:", torch.cuda.max_memory_allocated() / 1024**2, "MB")

#     total_params = sum(p.numel() for p in model.parameters())
#     total_buffers = sum(b.numel() for b in model.buffers())
#     bytes_per_elem = next(model.parameters()).element_size()  # 4=float32, 2=fp16/bf16

#     print("Params:", total_params)
#     print("Param mem:", (total_params*bytes_per_elem)/1024**2, "MB")
   

#     torch.cuda.reset_peak_memory_stats()
#     scaler = GradScaler(enabled=True)

#     with autocast(enabled=True):
#             out = model(x, attn_mask)
#             loss = out.mean()
    
#     print('loss:', loss)
#     scaler.scale(loss).backward()
#     print('loss:', loss)
#     # scaler.step(optimizer)
#     # scaler.update()

#     # # forward + backward
#     # out = model(x, attn_mask)
#     # loss = out.mean()
#     # loss.backward()

#     print("Current allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
#     print("Max allocated:", torch.cuda.max_memory_allocated() / 1024**2, "MB")
