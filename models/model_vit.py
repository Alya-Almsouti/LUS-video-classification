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




class HicoTransfromer(nn.Module):
    def __init__(self,state_dict_path, embedding_dim=256, num_classes=5,
                nhead = 4, num_layers = 4, dim_feedforward = 512, dropout = 0.1,
                freeze_image_encoder=0, backbone='resnet50',
                add_new_dropout_layer=0, p_proj=0.5, p_cat=0.5, average_and_concat = True, hierarchical = False):
        super(HicoTransfromer, self).__init__()

        self.backbone=backbone
        self.average_and_concat = average_and_concat

        # === IMAGE ENCODER ==============================
        self._init_image_encoder(embedding_dim,state_dict_path, p_proj, p_cat)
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
        elif backbone == 'resnet18':
            embedding_dim = 512
            dim_feedforward = 1024
 
        self.posenc = SinusoidalPositionalEncoding(embedding_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
            activation="gelu",
        )
        
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.hierarchical = hierarchical
        if self.hierarchical:
            self.cls_token = nn.Parameter(torch.zeros(1, 2, embedding_dim))  # (1, 2, D)

            final_layer_in_dim = embedding_dim
            if average_and_concat:
                final_layer_in_dim += embedding_dim
            # Heads
            self.head_binary = nn.Linear(final_layer_in_dim, 2)   # healthy vs unhealthy
            self.head_subtype = nn.Linear(final_layer_in_dim, 3)  # blines, consolidations, blines+consolidations

            # (optional) separate norms; or reuse one if you prefer
            self.norm_binary = nn.LayerNorm(final_layer_in_dim)
            self.norm_subtype = nn.LayerNorm(final_layer_in_dim)
        else:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            final_layer_in_dim = embedding_dim
            if average_and_concat:
                final_layer_in_dim += embedding_dim

            self.norm = nn.LayerNorm(final_layer_in_dim)
            
            if add_new_dropout_layer!=0:
                self.head = nn.Sequential(               
                    nn.Dropout(p=add_new_dropout_layer),
                    nn.Linear(final_layer_in_dim, num_classes)
            )
            else:
                self.head = nn.Linear(final_layer_in_dim, num_classes)
        

        self.freeze_image_encoder=freeze_image_encoder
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

        if freeze_image_encoder in [2, 3, 4]:
            self.linear_probe_layer = nn.Linear(embedding_dim, embedding_dim)

        print('inside init model: embedding dim:', embedding_dim, 'forward dim:', dim_feedforward)

    def _init_image_encoder(self, embedding_dim,state_dict_path,p_proj, p_cat):
        if self.backbone == 'hico':
            self.image_encoder = ResNetUSCL(embedding_dim,p_proj, p_cat)
            if not state_dict_path:
                state_dict_path = "/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth"
            print('Loading from ', state_dict_path, '...')
            state_dict = torch.load(state_dict_path, map_location="cpu")
            new_dict = {k: state_dict[k] for k in list(state_dict.keys())
                        if not (k.startswith('l')
                                | k.startswith('fc'))}  # # discard MLP and fc
            model_dict = self.image_encoder.state_dict()
            model_dict.update(new_dict)
            self.image_encoder.load_state_dict(model_dict)

        elif self.backbone in ['resnet50', 'resnet50_projected']:
            self.image_encoder = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)  
            self.image_encoder.fc = nn.Identity()
            # If a checkpoint is provided, load it
            if state_dict_path:
                state_dict = torch.load(state_dict_path, map_location="cpu")
                # Remove FC layer weights if present
                if isinstance(state_dict, dict):
                    state_dict = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
                self.image_encoder.load_state_dict(state_dict, strict=False)
        
        elif self.backbone in ['resnet18', 'resnet18_projected']:
            self.image_encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            self.image_encoder.fc = nn.Identity()
        elif self.backbone == 'usfm' or self.backbone == 'usfm_projected':
            self.image_encoder=VisionTransformer(norm_layer=partial(nn.LayerNorm, eps=1e-6))
            if not state_dict_path:
                state_dict_path = '/home/alya.almsouti/Desktop/Thesis/USFM/logs/finetune/Cls/class_labels_less/vit/USFM/linear_head/outputs/best_ckpt.pth'
            load_pretrained(state_dict_path, self.image_encoder)


        print('LOADED: ', self.backbone)

    def enable_full_finetuning(self, partial_unfreeze = False):
        """Unfreeze backbone and remove linear probe layer (if present)."""
        # Unfreeze the backbone
        for p in self.image_encoder.parameters():
            p.requires_grad = True
        if partial_unfreeze:
            for name, module in self.image_encoder.named_children():
                if name in ['features', 'l2']:
                    for param in module.parameters():
                        param.requires_grad = False
    
    def forward(self, x, attn_mask, return_embeddings=False, frame_number = None):
        """
            x: input of dimension(batch_size, num_frames, channels, height, width)
        """
        if frame_number is not None:
            B, T, C, H, W = x.size()
            if not (0 <= frame_number < T):
                raise IndexError(f"frame_number {frame_number} out of range [0, {T-1}]")

            x1 = x[:, frame_number, ...].contiguous().clone().detach().requires_grad_(True)

            feats = self.image_encoder(x1)
            if self.backbone in ('resnet50_projected', 'usfm_projected'):
                feats = self.proj(feats)
            if self.freeze_image_encoder in [2, 3, 4]:
                feats = self.linear_probe_layer(feats)

            # Scalar target: L2 norm of features (class-agnostic but effective for "where the model looks")
            target = (feats.float().pow(2).mean(dim=1)).sum()
            grads = torch.autograd.grad(target, x1, retain_graph=False, create_graph=False)[0]  # (B, C, H, W)

            sal = grads.abs().amax(dim=1, keepdim=True)  # (B, 1, H, W)
            smin = sal.view(B, -1).min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
            smax = sal.view(B, -1).max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
            sal = (sal - smin) / (smax - smin + 1e-8)

            return {
                "frame_embeddings": feats.unsqueeze(1),              # (B, 1, D)
                "saliency_map": sal,                                  # (B, 1, H, W)
                "saliency_frame_index": frame_number
            }, None


        batch_size = x.size(0)
        num_frames = x.size(1)
        x = x.reshape(-1, x.size(2), x.size(3), x.size(4)) # to (batch_size * num_frames, channels, height, width)
        frame_embeddings = self.image_encoder(x)
        if self.backbone == 'resnet50_projected' or self.backbone == 'usfm_projected':
            frame_embeddings = self.proj(frame_embeddings)
        if self.freeze_image_encoder in [2, 3, 4]:
            frame_embeddings = self.linear_probe_layer(frame_embeddings)
        frame_embeddings = frame_embeddings.reshape(batch_size, num_frames, -1)  # (batch size,frames,embedding dim)

        z_before_cls = self.posenc(frame_embeddings)                      # (B, T, D)
        if self.hierarchical:
            # === TWO CLS TOKENS ===
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)  # (B, 2, D)
            z = torch.cat([cls_tokens, z_before_cls], dim=1)        # (B, T+2, D)

            # key padding mask: add 2 "valid" tokens at front
            key_padding_mask = (attn_mask == 0)  # (B, T), True = pad
            cls_pad = torch.zeros(batch_size, 2, dtype=torch.bool, device=attn_mask.device)
            key_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1)  # (B, T+2)

            z = self.transformer(z, src_key_padding_mask=key_padding_mask)    # (B, T+2, D)

            # split out the CLS embeddings
            cls_binary = z[:, 0, :]     # (B, D)
            cls_subtype = z[:, 1, :]    # (B, D)
            frame_tokens = z[:, 2:, :]  # (B, T, D), if you still want them

            if self.average_and_concat:
                base_repr = frame_tokens.mean(dim=1)  # (B, D)
                emb_binary = self.norm_binary(torch.cat([cls_binary, base_repr], dim=-1))
                emb_subtype = self.norm_subtype(torch.cat([cls_subtype, base_repr], dim=-1))
            else:
                emb_binary = self.norm_binary(cls_binary)
                emb_subtype = self.norm_subtype(cls_subtype)

            logits_binary = self.head_binary(emb_binary)     # (B, 2)
            logits_subtype = self.head_subtype(emb_subtype)  # (B, 3)

            if return_embeddings:
                return {
                    "frame_embeddings": frame_embeddings,
                    "frame_embeddings_with_positional_encoding": z_before_cls,
                    "video_embedding_binary": emb_binary,
                    "video_embedding_subtype": emb_subtype,
                }, (logits_binary, logits_subtype)

            return logits_binary, logits_subtype
        
        # Normal non hierarchical way
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)         # (B, 1, D)
        z = torch.cat([cls_tokens, z_before_cls], dim=1)                 # (B, T+1, D)

        # Update key padding mask: add "valid" for CLS at front
        key_padding_mask = (attn_mask == 0)                   # (B, T)
        cls_pad = torch.zeros(batch_size, 1, dtype=torch.bool, device=attn_mask.device)
        key_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1) # (B, T+1)
        # Encode with Transformer
        z = self.transformer(z, src_key_padding_mask=key_padding_mask)  # (B, T+1, D)
        if self.average_and_concat:
            vid_emb = self.norm(torch.cat([z[:, 0, :], z[:, 1:, :].mean(dim=1)], dim=-1))
        else:
            vid_emb = self.norm(z[:, 0, :])                         # (B, D)

        logits = self.head(vid_emb)                             # (B, num_classes)
        if return_embeddings:
            return {
                "frame_embeddings":frame_embeddings,
                "frame_embeddings_with_positional_encoding":z_before_cls, 
                "video_embedding":vid_emb
            }, logits
        return logits


if __name__ == '__main__':
    model = HicoTransfromer(
        state_dict_path="/home/alyaalmsouti/VideoWise/checkpoints/hico/best_model.pth",
        embedding_dim=256, num_classes=4,
        nhead=1, num_layers=1,
        dim_feedforward=512, dropout=0,add_new_dropout_layer=0,
        freeze_image_encoder=False, backbone='hico'
    ).cuda()
    for name, module in model.image_encoder.named_children():
        num_params = sum(p.numel() for p in module.parameters())
        
        print(name)
        print(f"Number of parameters in this layer: {num_params}")
        if name in ['features', 'l2']:
            for param in module.parameters():
                param.requires_grad = False
    # Count parameters
    img_params = sum(p.numel() for p in model.image_encoder.parameters())
    trans_params = sum(p.numel() for p in model.transformer.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    print(f"Image Encoder Params: {img_params/1e6:.2f}M")
    print(f"Transformer Params:   {trans_params/1e6:.2f}M")
    print(f"Total Params:         {total_params/1e6:.2f}M")  

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params

    print(f"Total Params:          {total_params/1e6:.2f}M")
    print(f"Trainable Params:      {trainable_params/1e6:.2f}M")
    print(f"Non-Trainable Params:  {non_trainable_params/1e6:.2f}M") 
    # B, T, C, H, W = 1, 25, 3, 224, 224
    # x = torch.randn(B, T, C, H, W).cuda()
    # attn_mask = torch.ones(B, T, dtype=torch.long).cuda()
    # out = model(x, attn_mask)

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
