# test_ynet.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

def load_encoder_from_unet_ckpt(encoder, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["model_state"]

    encoder_state = {
        k.replace("encoder.", ""): v
        for k, v in state_dict.items()
        if k.startswith("encoder.")
    }

    encoder.load_state_dict(encoder_state, strict=True)


def get_encoder_dimensions(with_decoder_branch):
    #BROKEN FIX
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 64, 64)
        feats = self._encode(dummy)
        c_enc = feats[-1].shape[1]
        c_dec = None
        if with_decoder_branch:
            # only valid when use_masks=True (enforced above)
            dec_dummy = self.seg_model.decoder(feats)
            c_dec = dec_dummy.shape[1]
        return c_enc, c_dec
            

class YNetVideoModel(nn.Module):
    def __init__(self, feat_dim=256, num_classes=4,
                 encoder_name="resnet18",
                 nhead=8, num_transformer_layers=2, dim_feedforward=512,
                 average_and_concat=False, freeze_backbone=0,state_dict_path=None,
                with_decoder_branch = False, video_aggregator='transformer', use_masks = False):
        super().__init__()

        self.use_masks = use_masks
        self.video_aggregator = video_aggregator
        self.average_and_concat = bool(average_and_concat and video_aggregator == "transformer")
        self.with_decoder_branch = bool(with_decoder_branch and use_masks)


        if self.use_masks:
            self.seg_model = smp.Unet(encoder_name=encoder_name, encoder_weights="imagenet", in_channels=3, classes=1,)
            self.encoder = self.seg_model.encoder
        else:
            self.encoder = smp.encoders.get_encoder(name=encoder_name, in_channels=3, depth=5, weights="imagenet")
        
        if state_dict_path:
            if self.use_masks:
                ckpt = torch.load(state_dict_path, map_location = 'cpu')
                self.seg_model.load_state_dict(ckpt["model_state"])
            else:
                load_encoder_from_unet_ckpt(self.encoder, state_dict_path)

        # infer encoder final channels with a single dummy forward (no grad)
        c_enc, c_dec = 512, 16 #resnet18 

        self.freeze_backbone = freeze_backbone
        if freeze_backbone != 0:  #freeze all when 1 or 2
            for p in self.encoder.parameters():
                    p.requires_grad = False
        
        if freeze_backbone in [2, 3, 4]:
            self.linear_probe_layer = nn.Linear(c_enc, c_enc)


       # optional decoder branch (only if masks enabled)
        if self.with_decoder_branch:
            self.decoder_pool = nn.AdaptiveAvgPool2d(1)
            self.decoder_proj = nn.Linear(c_dec, feat_dim)
            self.fused_dim = feat_dim * 2
        else:
            self.fused_dim = feat_dim

        # video aggregation   + classifier
        if self.video_aggregator == "transformer":
            self.frame_proj = nn.Linear(c_enc, feat_dim)

            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.fused_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.fused_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                batch_first=False,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

            out_dim = self.fused_dim * 2 if self.average_and_concat else self.fused_dim
            self.classifier = nn.Linear(out_dim, num_classes)
        else:
            # attention pooling uses encoder channel dim (no projection)
            # if no projection remove the next and uncomment the one after
            self.frame_proj = nn.Linear(c_enc, feat_dim)
            # feat_dim= c_enc
            self.attention = nn.Linear(feat_dim, 1)
            self.classifier = nn.Linear(feat_dim, num_classes)

        
    def enable_full_finetuning(self, partial_unfreeze = False):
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
        feats = self.encoder(x)
        encoder_final = feats[-1]                           # (B*T, C_enc, Hf, Wf)

        # ---- add for Grad-CAM ----
        self._cam_feats = encoder_final
        self._cam_grads = None
        encoder_final.register_hook(lambda g: setattr(self, "_cam_grads", g))
        # --------------------------

        # seg output only if masks enabled
        seg_logits = None
        if self.use_masks:
            dec = self.seg_model.decoder(feats)
            seg_logits = self.seg_model.segmentation_head(dec)  # (B*T, num_seg_classes, H, W)
            seg_logits = seg_logits.view(B, T, *seg_logits.shape[1:]) # (B, T, num_seg_classes, H, W)

        # encoder embedding
        frame_emb = encoder_final.mean(dim=[2, 3])  # (B*T, C_enc)

        if self.freeze_backbone in [2, 3, 4]:
            frame_emb = self.linear_probe_layer(frame_emb) # (B*T, C_enc)

        # optional decoder branch embedding (only if allowed)
        if self.with_decoder_branch:
            dec_vec = self.decoder_pool(dec).flatten(1)   # (B*T, C_dec)
            dec_emb = self.decoder_proj(dec_vec)          # (B*T, feat_dim)
            enc_emb = self.frame_proj(frame_emb)          # (B*T, feat_dim)
            frame_emb = torch.cat([enc_emb, dec_emb], dim=1)  # (B*T, 2*feat_dim)  
        elif self.video_aggregator == "transformer":
            frame_emb = self.frame_proj(frame_emb)  # (B*T, feat_dim)

        if self.video_aggregator == "transformer":
            frame_emb = frame_emb.view(B, T, -1)          # (B, T, D)
            seq = frame_emb.permute(1, 0, 2)              # (T, B, D)

            cls = self.cls_token.expand(1, B, seq.shape[2])
            seq = torch.cat([cls, seq], dim=0)            # (T+1, B, D)

            cls_valid = torch.ones(B, 1, dtype=padding_mask.dtype, device=padding_mask.device)
            combined_valid = torch.cat([cls_valid, padding_mask], dim=1)
            src_key_padding_mask = ~combined_valid        # True == padded

            transformed = self.transformer(seq, src_key_padding_mask=src_key_padding_mask)

            cls_out = transformed[0]  # (B, D)

            if self.average_and_concat:
                frame_outputs = transformed[1:].permute(1, 0, 2)     # (B, T, D)
                valid_mask = padding_mask.float().unsqueeze(-1)      # (B, T, 1)
                summed = (frame_outputs * valid_mask).sum(dim=1)
                counts = valid_mask.sum(dim=1).clamp(min=1.0)
                avg_frames = summed / counts
                cls_out = torch.cat([cls_out, avg_frames], dim=1)

            logits = self.classifier(cls_out)

        else:
            # remove this if you dont want projection
            frame_emb = self.frame_proj(frame_emb)
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, C_enc)
            attn_logits = self.attention(frame_emb).squeeze(-1)  # (B, T)
            attn_logits = attn_logits.masked_fill(~padding_mask, float("-inf"))
            w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
            video_emb = (w * frame_emb).sum(dim=1)
            logits = self.classifier(video_emb)

        return seg_logits, logits
         
       

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # init model
    model = YNetVideoModel(feat_dim=256, num_seg_classes=1, num_classes=4).to(device)
    model.train()

    # dummy input
    B, T, C, H, W = 2, 5, 3, 128, 128
    videos = torch.randn(B, T, C, H, W, device=device)
    # padding_mask: True == valid frame. here make all frames valid for simplicity.
    padding_mask = torch.ones(B, T, dtype=torch.bool, device=device)

    # forward
    seg_logits, logits = model(videos, padding_mask)
    print("seg_logits.shape:", seg_logits.shape)  # (B, T, num_seg_classes, H, W)
    print("logits.shape:", logits.shape)          # (B, num_classes)

    # dummy targets & loss
    # classification target
    targets_cls = torch.randint(0, logits.size(1), (B,), device=device, dtype=torch.long)
    cls_loss = nn.CrossEntropyLoss()(logits, targets_cls)

    # segmentation target (binary for num_seg_classes=1)
    seg_target = torch.zeros_like(seg_logits, device=device)
    seg_loss = nn.BCEWithLogitsLoss()(seg_logits, seg_target)

    loss = cls_loss + seg_loss
    print("loss:", loss.item())

    # backward
    loss.backward()
    print("backward succeeded; sample grad (classifier.weight.mean):", model.classifier.weight.grad.mean().item())

if __name__ == "__main__":
    main()
