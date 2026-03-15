from functools import partial
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import timm
from timm.models.vision_transformer import PatchEmbed, Block


# ----------------------------
# Sin-cos positional embeddings (same as your code)
# ----------------------------
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w first
    grid = np.stack(grid, axis=0)
    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
    emb = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)  # (D/2,)
    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2)
    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    emb = np.concatenate([emb_sin, emb_cos], axis=1)
    return emb


# ----------------------------
# Attention capture (works for BOTH modes)
# - pass either your model (pretrained=False) or model.encoder (pretrained=True)
# ----------------------------
from types import MethodType

def enable_attn_capture(model, block_i: int, patch_to_patch_loss: bool = True):
    """
    Monkey-patch timm Attention.forward in block_i to store attention.

    If patch_to_patch_loss is True:
        model.blocks[block_i].attn.last_attn      # [B, H, N, N]  full matrix

    If patch_to_patch_loss is False:
        model.blocks[block_i].attn.last_attn_cls  # [B, H, N-1]  CLS -> patch (no CLS token)
    """
    attn = model.blocks[block_i].attn  # timm.models.vision_transformer.Attention

    def forward_with_capture(self, x):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )  # [3, B, H, N, Hd]
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn_weights = q @ k.transpose(-2, -1)      # [B, H, N, N]
        attn_weights = attn_weights.softmax(dim=-1) # pure softmax, pre-dropout

        if patch_to_patch_loss:
            # original behavior: store full matrix
            self.last_attn = attn_weights
        else:
            # fast mode: store only CLS -> patches (exclude CLS token)
            # shape: [B, H, N-1], where N-1 is number of patch tokens
            self.last_attn_cls = attn_weights[:, :, 0, 1:].contiguous()

        attn_weights = self.attn_drop(attn_weights)
        x = attn_weights @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    attn.forward = MethodType(forward_with_capture, attn)
    return model
# def enable_attn_capture(model, block_i, mode):
#     """
#     Monkey-patch timm Attention.forward in block_i to store:
#       model.blocks[block_i].attn.last_attn  # [B, H, T, T]
#     Stores the *pure softmax* attention (pre-dropout), with gradients.
#     """
#     attn = model.blocks[block_i].attn  # timm.models.vision_transformer.Attention

#     def forward_with_capture(self, x):
#         B, N, C = x.shape
#         qkv = (
#             self.qkv(x)
#             .reshape(B, N, 3, self.num_heads, self.head_dim)
#             .permute(2, 0, 3, 1, 4)
#         )  # [3, B, H, N, Hd]
#         q, k, v = qkv.unbind(0)
#         q, k = self.q_norm(q), self.k_norm(k)

#         q = q * self.scale
#         attn = q @ k.transpose(-2, -1)
#         attn = attn.softmax(dim=-1)
#         self.last_attn = attn  # [B, H, T, T]
#         attn = self.attn_drop(attn)
#         x = attn @ v

#         x = x.transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x

#     attn.forward = MethodType(forward_with_capture, attn)
#     return model


# ----------------------------
# Main Model
# ----------------------------
class VisionTransformerAutoencoder(nn.Module):
    """
    ViT-based Autoencoder (NO masking).
    - If pretrained=True: Encoder is a timm ViT backbone (Option A)
    - If pretrained=False: Encoder is your original PatchEmbed + Blocks
    Decoder: ViT blocks + linear head to predict patch pixels
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        mlp_ratio=4.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        norm_pix_loss=False,
        use_cls_token=True,
        out_act=None,  # "sigmoid" for outputs in [0,1]
        with_decoder=True,
        state_dict_path=None,
        pretrained=False,  # <----- NEW FLAG
        timm_name="vit_small_patch16_224",  # used only if pretrained=True
        keep_timm_pos_embed=True,  # if False, replace timm pos_embed with sin-cos
        disable_fused_attn=True,  # helps attention capture reliability
    ):
        super().__init__()

        self.in_chans = in_chans
        self.norm_pix_loss = norm_pix_loss
        self.use_cls_token = use_cls_token
        self.out_act = out_act
        self.with_decoder = with_decoder
        self.pretrained = pretrained

        # ----------------------------
        # Encoder
        # ----------------------------
        if self.pretrained:
            # Option A: timm encoder (pretrained backbone)
            self.encoder = timm.create_model(
                timm_name,
                pretrained=True,
                num_classes=0,     # no classifier head
                in_chans=in_chans  # keeps patch embed compatible if in_chans differs
            )

            # Ensure we have token outputs. For ViT in timm, forward_features returns tokens.
            # Pull encoder settings from timm model
            self.patch_embed = self.encoder.patch_embed
            self.blocks = self.encoder.blocks
            self.norm = self.encoder.norm

            # pos/cls from timm
            # (If user wants to use sin-cos instead, we can overwrite below.)
            if hasattr(self.encoder, "cls_token"):
                self.cls_token = self.encoder.cls_token
            else:
                self.cls_token = None

            if hasattr(self.encoder, "pos_embed"):
                self.pos_embed = self.encoder.pos_embed
            else:
                self.pos_embed = None

            # Make sure CLS usage matches what the timm model actually has
            # (Most ViT models do have CLS token)
            if self.cls_token is None:
                self.use_cls_token = False

            # Optional: disable fused attention so monkey-patching is consistent
            if disable_fused_attn:
                for blk in self.blocks:
                    if hasattr(blk, "attn") and hasattr(blk.attn, "fused_attn"):
                        blk.attn.fused_attn = False

            # Optional: overwrite timm pos_embed with sin-cos (NOT recommended if you want max benefit)
            if not keep_timm_pos_embed:
                self._init_sincos_encoder_pos_embed()

            # Encoder embed dim comes from timm model
            embed_dim = self.encoder.embed_dim

        else:
            # Original custom encoder (no pretrained weights)
            self.encoder = None
            self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
            num_patches = self.patch_embed.num_patches

            if use_cls_token:
                self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
                self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim), requires_grad=True)
            else:
                self.cls_token = None
                self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=True)

            self.blocks = nn.ModuleList(
                [
                    Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
                    for _ in range(depth)
                ]
            )
            self.norm = norm_layer(embed_dim)

            # init encoder weights (sin-cos + xavier)
            self._initialize_custom_encoder_weights()

        # ----------------------------
        # Decoder (same for both modes)
        # ----------------------------
        if self.with_decoder:
            # infer patch size & num_patches from patch_embed
            num_patches = self.patch_embed.num_patches
            p = self.patch_embed.patch_size[0]
            T = num_patches + (1 if self.use_cls_token else 0)

            self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

            self.decoder_pos_embed = nn.Parameter(torch.zeros(1, T, decoder_embed_dim), requires_grad=False)

            self.decoder_blocks = nn.ModuleList(
                [
                    Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
                    for _ in range(decoder_depth)
                ]
            )
            self.decoder_norm = norm_layer(decoder_embed_dim)
            self.decoder_pred = nn.Linear(decoder_embed_dim, p * p * in_chans, bias=True)

            # init decoder weights + sincos decoder pos
            self._initialize_decoder_weights()

        # ----------------------------
        # Optional: load from checkpoint
        # ----------------------------
        if state_dict_path is not None:
            self._load_weights(state_dict_path)
            print("Loaded weights successfully!!")

    # ----------------------------
    # Initialization helpers
    # ----------------------------
    def _init_sincos_encoder_pos_embed(self):
        """Overwrite encoder pos_embed (and cls init if needed) with sin-cos."""
        assert self.pos_embed is not None, "Encoder has no pos_embed to overwrite."
        grid_size = int(self.patch_embed.num_patches ** 0.5)
        pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size, cls_token=self.use_cls_token)
        with torch.no_grad():
            self.pos_embed.copy_(torch.from_numpy(pos).float().unsqueeze(0))
        if self.use_cls_token and (self.cls_token is not None):
            nn.init.normal_(self.cls_token, std=0.02)

    def _initialize_custom_encoder_weights(self):
        """Your original initialize_weights() but only for the custom encoder mode."""
        grid_size = int(self.patch_embed.num_patches ** 0.5)

        if self.use_cls_token:
            pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size, cls_token=True)
            self.pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))
            nn.init.normal_(self.cls_token, std=0.02)
        else:
            pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size, cls_token=False)
            self.pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))

        # init patch_embed like linear
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        self.apply(self._init_weights)

    def _initialize_decoder_weights(self):
        """Initialize decoder pos embed as sin-cos and init decoder weights."""
        grid_size = int(self.patch_embed.num_patches ** 0.5)
        dpos = get_2d_sincos_pos_embed(
            self.decoder_pos_embed.shape[-1],
            grid_size,
            cls_token=self.use_cls_token
        )
        with torch.no_grad():
            self.decoder_pos_embed.copy_(torch.from_numpy(dpos).float().unsqueeze(0))

        # Init decoder weights
        for m in [self.decoder_embed, self.decoder_pred]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

        for blk in self.decoder_blocks:
            blk.apply(self._init_weights)

        self.decoder_norm.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # ----------------------------
    # patchify / unpatchify
    # ----------------------------
    def patchify(self, imgs):
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], self.in_chans, h, p, w, p))
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * self.in_chans))
        return x

    def unpatchify(self, x):
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.in_chans))
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(shape=(x.shape[0], self.in_chans, h * p, w * p))
        return imgs

    # ----------------------------
    # Forward encoder
    # ----------------------------
    def forward_encoder(self, imgs, get_latent=False):
        if self.pretrained:
            # Use timm encoder path.
            # We want token outputs + optionally collect embeddings through blocks.
            x = self.encoder.patch_embed(imgs)

            if self.encoder.pos_embed is not None:
                # timm pos_embed already includes cls position if cls exists
                if self.encoder.cls_token is not None:
                    cls = self.encoder.cls_token.expand(x.shape[0], -1, -1)
                    x = torch.cat((cls, x), dim=1)
                x = x + self.encoder.pos_embed
            else:
                # no pos embed (rare)
                if self.encoder.cls_token is not None:
                    cls = self.encoder.cls_token.expand(x.shape[0], -1, -1)
                    x = torch.cat((cls, x), dim=1)

            if hasattr(self.encoder, "pos_drop"):
                x = self.encoder.pos_drop(x)

            if get_latent:
                embeddings_through_blocks = [x]

            for blk in self.encoder.blocks:
                x = blk(x)
                if get_latent:
                    embeddings_through_blocks.append(x)

            x = self.encoder.norm(x)

            if get_latent:
                return x, embeddings_through_blocks
            return x

        # Custom encoder (your original)
        x = self.patch_embed(imgs)  # [N, L, E]

        if self.use_cls_token:
            x = x + self.pos_embed[:, 1:, :]
            cls = self.cls_token + self.pos_embed[:, :1, :]
            cls = cls.expand(x.shape[0], -1, -1)
            x = torch.cat((cls, x), dim=1)  # [N, 1+L, E]
        else:
            x = x + self.pos_embed  # [N, L, E]

        if get_latent:
            embeddings_through_blocks = [x]

        for blk in self.blocks:
            x = blk(x)
            if get_latent:
                embeddings_through_blocks.append(x)

        x = self.norm(x)

        if get_latent:
            return x, embeddings_through_blocks
        return x

    # ----------------------------
    # Forward decoder
    # ----------------------------
    def forward_decoder(self, x):
        x = self.decoder_embed(x)  # [N, T, D]
        x = x + self.decoder_pos_embed

        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)

        x = self.decoder_pred(x)  # [N, T, p*p*C]

        if self.use_cls_token:
            x = x[:, 1:, :]  # drop cls => [N, L, p*p*C]

        if self.out_act == "sigmoid":
            x = x.sigmoid()

        return x

    # ----------------------------
    # Loss + main forward
    # ----------------------------
    def forward_loss(self, imgs, pred):
        target = self.patchify(imgs)  # [N, L, p*p*C]

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6).sqrt()

        loss = (pred - target) ** 2
        return loss.mean()

    def forward(self, imgs, noisy_imgs=None, get_latent=False, get_embed_latent=False):
        if noisy_imgs is None:
            noisy_imgs = imgs

        if get_embed_latent:
            latent, embeddings_through_blocks = self.forward_encoder(noisy_imgs, get_latent=True)
        else:
            latent = self.forward_encoder(noisy_imgs)

        if not self.with_decoder:
            if get_embed_latent:
                return latent, embeddings_through_blocks
            return latent

        pred = self.forward_decoder(latent)  # [N, L, p*p*C]
        loss = self.forward_loss(imgs, pred)

        if get_latent:
            return pred, latent
        return loss, pred

    # ----------------------------
    # Loading your checkpoints (unchanged behavior)
    # - If pretrained=True, loading a full AE checkpoint still works (if keys match).
    # - If you load an encoder-only checkpoint, you can set with_decoder=False.
    # ----------------------------
    def _load_weights(self, state_dict_path):
        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
        if "model_state" in state_dict and isinstance(state_dict["model_state"], dict):
            state_dict = state_dict["model_state"]

        if self.with_decoder:
            self.load_state_dict(state_dict, strict=True)
        else:
            enc_sd = {}
            for k, v in state_dict.items():
                if k.startswith(
                    (
                        "patch_embed.",
                        "pos_embed",
                        "cls_token",
                        "blocks.",
                        "norm.",
                        "encoder.",  # allow encoder.* checkpoints too
                    )
                ):
                    enc_sd[k] = v
            self.load_state_dict(enc_sd, strict=True)

        print("Loaded weights from checkpoint:", state_dict_path)


# ----------------------------
# Example usage
# ----------------------------
if __name__ == "__main__":
    # Pretrained encoder mode (Option A)
    model = VisionTransformerAutoencoder(
        pretrained=True,
        timm_name="vit_small_patch16_224",
        with_decoder=True,
        keep_timm_pos_embed=True,  # recommended for max pretrained benefit
        disable_fused_attn=True
    )

    # Patch attention capture on encoder block 3
    enable_attn_capture(model.encoder, block_i=3)

    x = torch.randn(2, 3, 224, 224)
    loss, pred = model(x)
    attn = model.encoder.blocks[3].attn.last_attn
    print("loss:", float(loss), "pred:", pred.shape, "attn:", attn.shape)

    # Non-pretrained custom mode (your old encoder)
    model2 = VisionTransformerAutoencoder(
        pretrained=False,
        img_size=224,
        patch_size=16,
        embed_dim=348,
        depth=6,
        num_heads=6,
        with_decoder=True
    )
    enable_attn_capture(model2, block_i=3)  # works because model2.blocks exists
    loss2, pred2 = model2(x)
    attn2 = model2.blocks[3].attn.last_attn
    print("loss2:", float(loss2), "pred2:", pred2.shape, "attn2:", attn2.shape)