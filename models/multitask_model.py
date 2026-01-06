# test_ynet.py
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class YNetVideoModel(nn.Module):
    def __init__(self, feat_dim=256, num_seg_classes=1, num_classes=4,
                 encoder_name="resnet18", encoder_weights="imagenet",
                 nhead=8, num_transformer_layers=2, dim_feedforward=512, in_ch=3, average_and_concat=False, freeze_backbone=0,state_dict_path=None, with_decoder_branch = False, video_aggregator='transformer'):
        super().__init__()
        self.average_and_concat = average_and_concat
        # pretrained SMP Unet
        self.seg_model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_ch,
            classes=num_seg_classes,
        )
        if state_dict_path:
            ckpt = torch.load(state_dict_path, map_location = 'cpu')
            self.seg_model.load_state_dict(ckpt["model_state"])
            print("LOADED BACKBONE")

        # infer encoder final channels with a single dummy forward (no grad)
        with torch.no_grad():
            dummy = torch.zeros(1, in_ch, 64, 64)
            feats = self.seg_model.encoder(dummy)
            c_enc = feats[-1].shape[1]

            # decoder output channels
            dec_dummy = self.seg_model.decoder(feats)
            c_dec = dec_dummy.shape[1]

        print(f'for {encoder_name} encoder features dim is {c_enc}')
        print(f'for {encoder_name} decoder last features dim is {c_dec}')

        # project encoder features -> feat_dim used by transformer
        self.frame_proj = nn.Linear(c_enc, feat_dim)

        self.with_decoder_branch = with_decoder_branch
        if self.with_decoder_branch:
            self.decoder_pool = nn.AdaptiveAvgPool2d(1)      
            self.decoder_proj = nn.Linear(c_dec, feat_dim)
            self.fused_dim = feat_dim * 2
        else:
            self.fused_dim = feat_dim

        self.video_aggregator = video_aggregator
        if self.video_aggregator == 'transformer':
            # transformer + cls token
            self.cls_token = nn.Parameter(torch.zeros(1, 1, self.fused_dim))
            encoder_layer = nn.TransformerEncoderLayer(d_model=self.fused_dim, nhead=nhead,
                                                    dim_feedforward=dim_feedforward, batch_first=False)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
        else:
            self.attention =  nn.Linear(self.fused_dim, 1)

        # classifier
        if self.average_and_concat:
            self.classifier = nn.Linear(self.fused_dim * 2, num_classes)
        else:
            self.classifier = nn.Linear(self.fused_dim, num_classes)
        
        if freeze_backbone != 0:
            for p in self.seg_model.parameters():
                    p.requires_grad = False
        
        if freeze_backbone in [2, 3, 4]:
            self.linear_probe_layer = nn.Linear(embedding_dim, embedding_dim)
        

    def forward(self, videos, padding_mask):
        """
        videos: (B, T, C, H, W)
        padding_mask: (B, T) bool with True == valid
        returns:
          seg_logits: (B, T, num_seg_classes, H, W)
          logits: (B, num_classes)
        """
        B, T, C, H, W = videos.shape
        x = videos.view(B * T, C, H, W)                   # (B*T, C, H, W)

        # run encoder once
        features = self.seg_model.encoder(x)               # list of encoder features
        encoder_final = features[-1]                       # (B*T, C_enc, Hf, Wf)

        # segmentation: decoder + head
        dec = self.seg_model.decoder(features)
        seg_logits = self.seg_model.segmentation_head(dec) # (B*T, num_seg_classes, H, W)
        seg_logits = seg_logits.view(B, T, *seg_logits.shape[1:])  # (B, T, num_seg_classes, H, W)

        # embedding from encoder final feature
         # encoder embedding
        pooled = encoder_final.mean(dim=[2, 3])          # (B*T, C_enc)
        frame_emb = self.frame_proj(pooled)             # (B*T, D)

        # optional decoder branch
        if self.with_decoder_branch:
            # pool decoder feature map to vector
            dec_vec = self.decoder_pool(dec).flatten(1)  # (B*T, C_dec)
            dec_emb = self.decoder_proj(dec_vec)         # (B*T, D)
            frame_emb = torch.cat([frame_emb, dec_emb], dim=1)  # (B*T, 2D)


        frame_emb = frame_emb.view(B, T, -1)               # (B, T, fused_dim)

        if self.video_aggregator == 'transformer':
        # prepare for transformer: (T, B, D)
            seq = frame_emb.permute(1, 0, 2)                   # (T, B, D)
            T_, B_, D = seq.shape

            # prepend CLS token
            cls = self.cls_token.expand(1, B, D)               # (1, B, D)
            seq = torch.cat([cls, seq], dim=0)                 # (T+1, B, D)

            # build src_key_padding_mask for length T+1 (True = padded)
            cls_valid = torch.ones(B, 1, dtype=padding_mask.dtype, device=padding_mask.device)
            combined_valid = torch.cat([cls_valid, padding_mask], dim=1)  # (B, T+1), True==valid
            src_key_padding_mask = ~combined_valid

            # transformer
            transformed = self.transformer(seq, src_key_padding_mask=src_key_padding_mask)  # (T+1, B, D)

            # CLS output as video representation
            cls_out = transformed[0]                            # (B, D)
            if self.average_and_concat:
                frame_outputs = transformed[1:]                 # (T, B, D)
                frame_outputs = frame_outputs.permute(1, 0, 2)  # (B, T, D)

                # average only valid (non-padded) frames
                valid_mask = padding_mask.float().unsqueeze(-1) # (B, T, 1)
                summed = (frame_outputs * valid_mask).sum(dim=1)  # (B, D)
                counts = valid_mask.sum(dim=1).clamp(min=1.0)     # (B, 1)
                avg_frames = summed / counts                      # (B, D)

                # concatenate CLS + averaged frames
                cls_out = torch.cat([cls_out, avg_frames], dim=1) 
            logits = self.classifier(cls_out)                   # (B, num_classes)
        
        else:
            attn_logits = self.attention(frame_emb).squeeze(-1)      # (B, T)

            attn_logits = attn_logits.masked_fill(~padding_mask, float("-inf"))

            w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)      # (B, T, 1)

            video_emb = (w * frame_emb).sum(dim=1)                   # (B, D)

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
