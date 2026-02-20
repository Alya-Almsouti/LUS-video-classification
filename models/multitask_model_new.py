# test_ynet.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from models.model_baseline import SinusoidalPositionalEncoding

def load_encoder_from_unet_ckpt(encoder, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model_state"]

    encoder_state = {
        k.replace("encoder.", ""): v
        for k, v in state_dict.items()
        if k.startswith("encoder.")
    }
    encoder.load_state_dict(encoder_state, strict=True)

            

class YNetVideoModelNew(nn.Module):
    def __init__(self, encoder_name="resnet18",video_aggregator='transformer',
                 embedding_dim=256, num_classes=4,state_dict_path=None,
                with_decoder_branch = False, use_masks = False, use_multiple_features_from_encoder = False):
        super().__init__()

        self.use_masks = use_masks
        self.video_aggregator = video_aggregator
        self.use_multiple_features_from_encoder= use_multiple_features_from_encoder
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
        if encoder_name == "resnet18":
            c_enc, c_dec = 512, 16 #resnet18
            if self.use_multiple_features_from_encoder:
                c_enc = 512+256+128
            self.projection_layer = nn.Linear(c_enc, embedding_dim) 

        # freeze backbone to linear probe in the first few layers
        for p in self.encoder.parameters():
            p.requires_grad = False

       # optional decoder branch (only if masks enabled)
        # if self.with_decoder_branch:
        #     self.decoder_pool = nn.AdaptiveAvgPool2d(1)
        #     self.decoder_proj = nn.Linear(c_dec, embedding_dim)
        #     self.fused_dim = embedding_dim * 2
        # else:
        #     self.fused_dim = embedding_dim

        # video aggregation   + classifier
        if self.video_aggregator == "transformer":
            num_layers, nhead, dim_feedforward, dropout = 2, 4, 1024, 0.3
            self.posenc = SinusoidalPositionalEncoding(embedding_dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embedding_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            self.norm = nn.LayerNorm(embedding_dim)
            self.head = nn.Linear(embedding_dim, num_classes)
        elif self.video_aggregator == 'weighted_pooling':
            # attention pooling uses encoder channel dim (no projection)
            self.attention = nn.Linear(embedding_dim, 1)
            self.head = nn.Linear(embedding_dim, num_classes)

        
    def enable_full_finetuning(self, partial_unfreeze = False):
        """Unfreeze encoder"""
  
        for name, module in self.encoder.named_children():
            if name in ['layer4', 'layer3']:
                for p in module.parameters():
                        p.requires_grad = True
                print(name)

    def forward(self, videos, attn_mask):
        """
        videos: (B, T, C, H, W)
        attn_mask: (B, T) bool, True == valid with 1=valid, 0=pad
        returns: (seg_logits or None, logits)
        """
        B, T, C, H, W = videos.shape
        x = videos.view(B * T, C, H, W)                   # (B*T, C, H, W)

        # run encoder once
        feats = self.encoder(x)
        for i, f in enumerate(feats):
                print(f"feat {i} shape: {f.shape}")
        encoder_final = feats[-1]                           # (B*T, C_enc, Hf, Wf)

        # ---- add for Grad-CAM ----
        # self._cam_feats = encoder_final
        # self._cam_grads = None
        # encoder_final.register_hook(lambda g: setattr(self, "_cam_grads", g))
        # --------------------------

        # seg output only if masks enabled
        seg_logits = None
        if self.use_masks:
            dec = self.seg_model.decoder(feats)
            seg_logits = self.seg_model.segmentation_head(dec)  # (B*T, num_seg_classes, H, W)
            seg_logits = seg_logits.view(B, T, *seg_logits.shape[1:]) # (B, T, num_seg_classes, H, W)

        # encoder embedding
        frame_emb = encoder_final.mean(dim=[2, 3])  # (B*T, C_enc)

        # if self.freeze_backbone in [2, 3, 4]:
        #     frame_emb = self.linear_probe_layer(frame_emb) # (B*T, C_enc)

        # optional decoder branch embedding (only if allowed)
        # if self.with_decoder_branch:
        #     dec_vec = self.decoder_pool(dec).flatten(1)   # (B*T, C_dec)
        #     dec_emb = self.decoder_proj(dec_vec)          # (B*T, feat_dim)
        #     enc_emb = self.projection_layer(frame_emb)          # (B*T, feat_dim)
        #     frame_emb = torch.cat([enc_emb, dec_emb], dim=1)  # (B*T, 2*feat_dim)  
        # elif self.video_aggregator == "transformer":
        #     frame_emb = self.projection_layer(frame_emb)  # (B*T, feat_dim)

        if self.video_aggregator == "transformer":
            frame_emb = frame_emb.view(B, T, -1)          # (B, T, D)
            z = self.posenc(frame_emb)  # (B, T, D)
            cls = self.cls_token.expand(B, 1, -1)  # (B, 1, D)
            z = torch.cat([cls, z], dim=1)         # (B, T+1, D)

            key_padding_mask = (attn_mask == 0)    # (B, T) True=pad
            cls_pad = torch.zeros(B, 1, dtype=torch.bool, device=attn_mask.device)
            key_padding_mask = torch.cat([cls_pad, key_padding_mask], dim=1)  # (B, T+1)

            z = self.transformer(z, src_key_padding_mask=key_padding_mask)    # (B, T+1, D)

            vid_emb = torch.cat([z[:, 0], z[:, 1:].mean(dim=1)], dim=-1)
            vid_emb = self.norm(vid_emb)
            logits = self.head(vid_emb)

        else:
            frame_emb = frame_emb.view(B, T, -1)  # (B, T, D)
            # attention scores per frame
            attn_logits = self.attention(frame_emb).squeeze(-1)  # (B, T)

            # mask out padded frames
            padding_mask = (attn_mask == 0)                      # (B, T)
            attn_logits = attn_logits.masked_fill(padding_mask, float("-inf"))

            w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)  # (B, T, 1)
            vid_emb = (w * frame_emb).sum(dim=1)                 # (B, D)
            logits = self.head(vid_emb)

        return seg_logits, logits
         
       
from utils.core import count_trainable_params
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # init model
    model = YNetVideoModelNew(
        encoder_name="resnet18",
        video_aggregator="transformer",
        embedding_dim=256,
        num_classes=4,
        use_masks=True, 
    ).to(device)
    model.train()
    # model.enable_full_finetuning()
    print(f"Trainable params: {count_trainable_params(model)/1e6:.2f}M")
    # # dummy input
    B, T, C, H, W = 2, 150, 3, 128, 128
    seg_target = torch.zeros(B, T, 1, H, W)
    # seg_target[0, 1:20, :, 20:40, 20:40] = 1.0
    # seg_target[1, 3:5, :, 10:30, 10:30] = 1.0
    # tgt_flat  = seg_target.reshape(B * T, seg_target.shape[2], seg_target.shape[3], seg_target.shape[4])
    # print(tgt_flat.shape)
    # has_foreground = tgt_flat.view(B * T, -1).sum(dim=1) > 0
    # n_selected = int(has_foreground.sum().item())
    # print(n_selected)
    videos = torch.randn(B, T, C, H, W, device=device)

    # padding_mask: True == valid frame. here make all frames valid for simplicity.
    padding_mask = torch.ones(B, T, dtype=torch.bool, device=device)

    # # forward
    seg_logits, logits = model(videos, padding_mask)
    # print("seg_logits.shape:", seg_logits.shape)  # (B, T, num_seg_classes, H, W)
    # print("logits.shape:", logits.shape)          # (B, num_classes)

    # # dummy targets & loss
    # # classification target
    # targets_cls = torch.randint(0, logits.size(1), (B,), device=device, dtype=torch.long)
    # cls_loss = nn.CrossEntropyLoss()(logits, targets_cls)

    # # segmentation target (binary for num_seg_classes=1)
    # # seg_target = torch.zeros_like(seg_logits, device=device)
    # # seg_loss = nn.BCEWithLogitsLoss(reduction="sum")(seg_logits, seg_target)
    # seg_loss, n_selected, dice  = segmentation_loss_skip_empty(seg_logits, seg_target)
    # print("Frames with foreground:", n_selected)
    # print("Dice:", dice)
    # print(cls_loss, seg_loss)
    # loss = cls_loss + seg_loss
    # print("loss:", loss.item())

    # # backward
    # loss.backward()
    # print("backward succeeded; sample grad (classifier.weight.mean):", model.head.weight.grad.mean().item())

if __name__ == "__main__":
    main()
