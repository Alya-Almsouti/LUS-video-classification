# test_ynet.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from models.vit_autoencoder import VisionTransformerAutoencoder

            

class DAE_Downstream(nn.Module):
    def __init__(self, feat_dim=256, num_classes=4,img_size=224,
                 nhead=8, num_transformer_layers=2, dim_feedforward=512,
                 average_and_concat=False, freeze_backbone=0,state_dict_path=None, video_aggregator='transformer'):
        super().__init__()

        self.video_aggregator = video_aggregator
        self.average_and_concat = bool(average_and_concat and video_aggregator == "transformer")

        self.encoder = VisionTransformerAutoencoder(img_size=img_size, with_decoder=False,state_dict_path=state_dict_path)

        c_enc = 768

        self.freeze_backbone = freeze_backbone
        if freeze_backbone != 0:  #freeze all when 1 or 2
            for p in self.encoder.parameters():
                    p.requires_grad = False

        if freeze_backbone == 0:
            for name, module in self.encoder.blocks.named_children():
                if int(name) < 2:
                    for p in module.parameters():
                        p.requires_grad = False
        
        if freeze_backbone in [2, 3, 4]:
            self.linear_probe_layer = nn.Linear(c_enc*2, c_enc*2)

        self.fused_dim = feat_dim

        # video aggregation  + classifier
        if self.video_aggregator == "transformer":
            self.frame_proj = nn.Linear(c_enc * 2, feat_dim)

            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.fused_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.fused_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

            out_dim = self.fused_dim * 2 if self.average_and_concat else self.fused_dim
            self.classifier = nn.Linear(out_dim, num_classes)
        else:
            # attention pooling uses encoder channel dim (no projection)
            # if no projection remove the next and uncomment the one after
            self.frame_proj = nn.Linear(c_enc * 2, feat_dim)
            # feat_dim= c_enc
            self.attention = nn.Linear(feat_dim, 1)
            self.classifier = nn.Linear(feat_dim, num_classes)

        
    def enable_full_finetuning(self):
        """Unfreeze encoder"""
        for p in self.encoder.parameters():
            p.requires_grad = True

    def forward(self, videos, padding_mask):
        """
        videos: (B, T, C, H, W)
        padding_mask: (B, T) bool, True == valid
        returns: (seg_logits or None, logits)
        """
        B, T, C, H, W = videos.shape
        x = videos.view(B * T, C, H, W)                   # (B*T, C, H, W)

        # run encoder once
        feats = self.encoder(x) #(B*T, num_patches+1, 768)
        # Apply mean pooling and concat with cls token
        cls_token = feats[:, 0]  # (B*T, 768)
        frame_emb = feats[:, 1:].mean(dim=1)  # (B*T, 768)
        frame_emb = torch.cat([cls_token, frame_emb], dim=1)  # (B*T, 1536) 

        # # ---- add for Grad-CAM ----
        # self._cam_feats = encoder_final
        # self._cam_grads = None
        # encoder_final.register_hook(lambda g: setattr(self, "_cam_grads", g))
        # --------------------------


        if self.freeze_backbone in [2, 3, 4]:
            frame_emb = self.linear_probe_layer(frame_emb) # (B*T, C_enc)

        frame_emb = self.frame_proj(frame_emb)  # (B*T, feat_dim)

        if self.video_aggregator == "transformer":
            frame_emb = frame_emb.view(B, T, -1)          # (B, T, D)

            cls = self.cls_token.expand(B, 1, frame_emb.size(-1))  # (B, 1, D)

            seq = torch.cat([cls, frame_emb], dim=1)  # (B, T+1, D)

            cls_valid = torch.ones(B, 1, dtype=padding_mask.dtype, device=padding_mask.device)  # (B, 1)
            combined_valid = torch.cat([cls_valid, padding_mask], dim=1)  # (B, T+1)
            src_key_padding_mask = ~combined_valid  # True == padded

            transformed = self.transformer(seq, src_key_padding_mask=src_key_padding_mask)  # (B, T+1, D)

            cls_out = transformed[:, 0, :]  # (B, D)

            if self.average_and_concat:
                frame_outputs = transformed[:, 1:, :]   # (B, T, D)
                valid_mask = padding_mask.float().unsqueeze(-1)  # (B, T, 1)
                summed = (frame_outputs * valid_mask).sum(dim=1) # (B, D)
                counts = valid_mask.sum(dim=1).clamp(min=1.0)    # (B, 1)
                avg_frames = summed / counts                      # (B, D)
                cls_out = torch.cat([cls_out, avg_frames], dim=1) # (B, 2D)

            logits = self.classifier(cls_out)

        else:
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, C_enc)
            attn_logits = self.attention(frame_emb).squeeze(-1)  # (B, T)
            attn_logits = attn_logits.masked_fill(~padding_mask, float("-inf"))
            w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
            video_emb = (w * frame_emb).sum(dim=1)
            logits = self.classifier(video_emb)

        return None, logits
         
       

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # init model
    model = DAE_Downstream(feat_dim=256, num_classes=4, state_dict_path='/home/alyaalmsouti/VideoWise/checkpoints/dae_20260109_220615/fold_0/best.pt').to(device)
    model.train()

    # dummy input
    B, T, C, H, W = 2, 5, 3, 224, 224
    videos = torch.randn(B, T, C, H, W, device=device)
    # padding_mask: True == valid frame. here make all frames valid for simplicity.
    padding_mask = torch.ones(B, T, dtype=torch.bool, device=device)

    # forward
    _, logits = model(videos, padding_mask)
    # print("seg_logits.shape:", seg_logits.shape)  # (B, T, num_seg_classes, H, W)
    print("logits.shape:", logits.shape)          # (B, num_classes)

    # dummy targets & loss
    # classification target
    targets_cls = torch.randint(0, logits.size(1), (B,), device=device, dtype=torch.long)
    cls_loss = nn.CrossEntropyLoss()(logits, targets_cls)

    # segmentation target (binary for num_seg_classes=1)
    # seg_target = torch.zeros_like(seg_logits, device=device)
    # seg_loss = nn.BCEWithLogitsLoss()(seg_logits, seg_target)

    loss = cls_loss #+ seg_loss
    print("loss:", loss.item())

    # backward
    # loss.backward()
    # print("backward succeeded; sample grad (classifier.weight.mean):", model.classifier.weight.grad.mean().item())

if __name__ == "__main__":
    main()
