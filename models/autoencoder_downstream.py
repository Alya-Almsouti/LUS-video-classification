# test_ynet.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from models.vit_autoencoder import VisionTransformerAutoencoder
from models.model_baseline import SinusoidalPositionalEncoding
from torchinfo import summary


class DAE_Downstream(nn.Module):
    def __init__(self,encoder_model_cfg, embedding_dim=512, num_classes=4,img_size=224,
                freeze_backbone=0,state_dict_path=None, video_aggregator='transformer', patch_agg = 'cls'):
        super().__init__()
        self.patch_agg = patch_agg
        
        self.video_aggregator = video_aggregator

        self.encoder = VisionTransformerAutoencoder(
            img_size=img_size,
            patch_size=encoder_model_cfg["encoder"]["patch_size"],
            embed_dim=encoder_model_cfg["encoder"]["embed_dim"],
            depth=encoder_model_cfg["encoder"]["depth"],
            num_heads=encoder_model_cfg["encoder"]["num_heads"],
            mlp_ratio=encoder_model_cfg["encoder"]["mlp_ratio"],
            decoder_embed_dim=encoder_model_cfg["decoder"]["embed_dim"],
            decoder_depth=encoder_model_cfg["decoder"]["depth"],
            decoder_num_heads=encoder_model_cfg["decoder"]["num_heads"],
            with_decoder=False,
            state_dict_path=state_dict_path
        )

        c_enc = encoder_model_cfg['encoder']['embed_dim']
        if self.patch_agg == 'weighted_pooling':
            self.patch_attn = nn.Linear(c_enc, 1)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone > 0:  #freeze all when 1 or 2
            for p in self.encoder.parameters():
                    p.requires_grad = False
        
        if freeze_backbone == 0:
            for name, module in self.encoder.blocks.named_children():
                if int(name) < 7:
                    for p in module.parameters():
                        p.requires_grad = False
        
        if freeze_backbone < 0:
            for name, module in self.encoder.blocks.named_children():
                if int(name) <= (12 + freeze_backbone):
                    print('name', name)
                    for p in module.parameters():
                        p.requires_grad = False

        # change from mean pooling to only taking the cls token
        if freeze_backbone == 2:
            self.linear_probe_layer = nn.Linear(c_enc, c_enc)

        # video aggregation  + classifier
        if self.video_aggregator == "transformer":
            self.frame_proj = nn.Linear(c_enc, embedding_dim)

            num_layers, nhead, dim_feedforward, dropout = 2, 4, 1024, 0.3

            self.posenc = SinusoidalPositionalEncoding(embedding_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim, nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout, batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            self.norm = nn.LayerNorm(embedding_dim*2)
            self.classifier = nn.Linear(embedding_dim*2, num_classes)
        else:
            # attention pooling uses encoder channel dim (no projection)
            # if no projection remove the next and uncomment the one after
            self.frame_proj = nn.Linear(c_enc, embedding_dim)
            # feat_dim= c_enc
            self.attention = nn.Linear(embedding_dim, 1)
            self.classifier = nn.Linear(embedding_dim, num_classes)

        
    def enable_full_finetuning(self):
        """Unfreeze encoder"""
        for p in self.encoder.parameters():
            p.requires_grad = True
            
        for name, module in self.encoder.blocks.named_children():
            if int(name) < 7:
                for p in module.parameters():
                    p.requires_grad = False

    def forward(self, videos, attn_mask, get_embed_latent = False):
        """
        videos: (B, T, C, H, W)
        attn_mask: (B, T) bool, True == valid
        returns: (seg_logits or None, logits)
        """
        B, T, C, H, W = videos.shape
        x = videos.view(B * T, C, H, W)                   # (B*T, C, H, W)

        # run encoder once
        if get_embed_latent:
            return self.encoder(x, get_embed_latent=True)
        feats = self.encoder(x) #(B*T, num_patches+1, 768)
        if len(feats) == 2:
            feats = feats[0]
        # Apply mean pooling and concat with cls token
        if self.patch_agg == 'cls':
            cls_token = feats[:, 0]  # (B*T, 768)
            frame_emb = cls_token  
        elif self.patch_agg == 'weighted_pooling':
            patch_tokens = feats[:, 1:, :]           # (B*T, 196, c_enc)
            scores = self.patch_attn(patch_tokens)   # (B*T, 196, 1)
            weights = torch.softmax(scores, dim=1)   # normalize over patches
            frame_emb = (weights * patch_tokens).sum(dim=1)  # (B*T, c_enc)
        
        # # ---- add for Grad-CAM ----
        # self._cam_feats = encoder_final
        # self._cam_grads = None
        # encoder_final.register_hook(lambda g: setattr(self, "_cam_grads", g))
        # --------------------------


        if self.freeze_backbone in [2]:
            frame_emb = self.linear_probe_layer(frame_emb) # (B*T, C_enc)

        frame_emb = self.frame_proj(frame_emb)  # (B*T, feat_dim)
        frame_emb_save = frame_emb
        
        if self.video_aggregator == "transformer":
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, D)
            z = self.posenc(frame_emb)  # (B, T, D)

            cls = self.cls_token.expand(B, 1, -1)  # (B, 1, D)
            z = torch.cat([cls, z], dim=1)         # (B, T+1, D)

            key_padding_mask = (attn_mask == 0)    # (B, T) True=pad
            cls_pad = torch.zeros(B, 1, dtype=torch.bool, device=attn_mask.device)
            key_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1)  # (B, T+1)

            z = self.transformer(z, src_key_padding_mask=key_padding_mask)    # (B, T+1, D)

            vid_emb = torch.cat([z[:, 0], z[:, 1:].mean(dim=1)], dim=-1)
            vid_emb = self.norm(vid_emb)
            logits = self.classifier(vid_emb)
            if get_latent:
                return {'vid_cls': z[:, 1:].mean(dim=1), 'images_cls_tokens': frame_emb_save, 'logit': logits}

        else:
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, C_enc)
            attn_logits = self.attention(frame_emb).squeeze(-1)  # (B, T)
            attn_logits = attn_logits.masked_fill(~attn_mask, float("-inf"))
            w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
            video_emb = (w * frame_emb).sum(dim=1)
            logits = self.classifier(video_emb)

        return None, logits
         
       

def main():
    device = torch.device("cuda:1")

    # init model
    model = DAE_Downstream(embedding_dim=512, num_classes=4, state_dict_path='/data/alyaalmsouti/checkpoints/dae_pretraining_base/fold_0/best.pt').to(device)

   
    # model.train()

    # dummy input
    B, T, C, H, W = 2, 150, 3, 224, 224
    videos = torch.randn(B, T, C, H, W, device=device)
    # padding_mask: True == valid frame. here make all frames valid for simplicity.
    padding_mask = torch.ones(B, T, dtype=torch.bool, device=device)

    # forward
    _, logits = model(videos, padding_mask)
    # print("seg_logits.shape:", seg_logits.shape)  # (B, T, num_seg_classes, H, W)
    print("logits.shape:", logits.shape)          # (B, num_classes)

    # dummy targets & loss
    # classification target
    # targets_cls = torch.randint(0, logits.size(1), (B,), device=device, dtype=torch.long)
    # cls_loss = nn.CrossEntropyLoss()(logits, targets_cls)

    # segmentation target (binary for num_seg_classes=1)
    # seg_target = torch.zeros_like(seg_logits, device=device)
    # seg_loss = nn.BCEWithLogitsLoss()(seg_logits, seg_target)

    # loss = cls_loss #+ seg_loss
    # print("loss:", loss.item())

    # backward
    # loss.backward()
    # print("backward succeeded; sample grad (classifier.weight.mean):", model.classifier.weight.grad.mean().item())

if __name__ == "__main__":
    main()
