from functools import partial
import torch
import torch.nn as nn
import numpy as np
from timm.models.vision_transformer import PatchEmbed, Block
from torchinfo import summary
from functools import partial
def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb

def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb

class VisionTransformerAutoencoder(nn.Module):
    """
    ViT-based Autoencoder (NO masking).
    Encoder: ViT blocks over all patch tokens (+ optional CLS)
    Decoder: ViT blocks + linear head to predict patch pixels
    """
    def __init__(self,
                 img_size=224, patch_size=16, in_chans=3,
                 embed_dim=768, depth=12, num_heads=12,
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=16,
                 mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=1e-6),
                 norm_pix_loss=False,
                 use_cls_token=True,
                 out_act=None,  # set to "sigmoid" if you want outputs in [0,1]
                 with_decoder=True,
                 state_dict_path=None
                 ):
        super().__init__()
        self.in_chans = in_chans
        self.norm_pix_loss = norm_pix_loss
        self.use_cls_token = use_cls_token
        self.out_act = out_act
        self.with_decoder = with_decoder


        # --- Patch embedding ---
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches  # L

        # --- Encoder pos + (optional) CLS ---
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim),
                                          requires_grad=True)
        else:
            self.cls_token = None
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim),
                                          requires_grad=True)

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio,
                  qkv_bias=True, norm_layer=norm_layer)
            for _ in range(depth)
        ])
        self.norm = norm_layer(embed_dim)

        # --- Decoder (only if wanted) ---
        if self.with_decoder:
            self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)

            if use_cls_token:
                self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim),
                                                    requires_grad=False)
            else:
                self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_embed_dim),
                                                    requires_grad=False)

            self.decoder_blocks = nn.ModuleList([
                Block(decoder_embed_dim, decoder_num_heads, mlp_ratio,
                    qkv_bias=True, norm_layer=norm_layer)
                for _ in range(decoder_depth)
            ])
            self.decoder_norm = norm_layer(decoder_embed_dim)
            # predict pixels per patch
            self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans, bias=True)

        self.initialize_weights()

        if state_dict_path is not None:
            self._load_weights(state_dict_path)
            print("Loaded weights successfuly!!")

    def initialize_weights(self):
        # sin-cos positional embeddings (frozen)
        grid_size = int(self.patch_embed.num_patches ** 0.5)

        if self.use_cls_token:
            pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size, cls_token=True)
            self.pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))

            if self.with_decoder:
                dpos = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], grid_size, cls_token=True)
                self.decoder_pos_embed.data.copy_(torch.from_numpy(dpos).float().unsqueeze(0))

            nn.init.normal_(self.cls_token, std=.02)
        else:
            pos = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], grid_size, cls_token=False)
            self.pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))

            if self.with_decoder:
                dpos = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], grid_size, cls_token=False)
                self.decoder_pos_embed.data.copy_(torch.from_numpy(dpos).float().unsqueeze(0))

        # init patch_embed like linear
        w = self.patch_embed.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # --- patchify / unpatchify reused from your code ---
    def patchify(self, imgs):
        p = self.patch_embed.patch_size[0]
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], self.in_chans, h, p, w, p))
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * self.in_chans))
        return x

    def unpatchify(self, x):
        p = self.patch_embed.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]
        x = x.reshape(shape=(x.shape[0], h, w, p, p, self.in_chans))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], self.in_chans, h * p, w * p))
        return imgs

    # --- forward passes ---
    def forward_encoder(self, imgs, get_latent=False):
        x = self.patch_embed(imgs)  # [N, L, E]

        if self.use_cls_token:
            x = x + self.pos_embed[:, 1:, :]
            cls = self.cls_token + self.pos_embed[:, :1, :]
            cls = cls.expand(x.shape[0], -1, -1)
            x = torch.cat((cls, x), dim=1)  # [N, 1+L, E]
        else:
            x = x + self.pos_embed  # [N, L, E]
        if get_latent:
            embeddings_through_blocks = []
            embeddings_through_blocks.append(x)
        for blk in self.blocks:
            x = blk(x)
            if get_latent:
                embeddings_through_blocks.append(x)
        x = self.norm(x)
        if get_latent:
            return x, embeddings_through_blocks
        return x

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

    def forward_loss(self, imgs, pred):
        target = self.patchify(imgs)  # [N, L, p*p*C]

        if self.norm_pix_loss:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1.e-6).sqrt()

        loss = (pred - target) ** 2
        return loss.mean()

    def forward(self, imgs, noisy_imgs=None, get_latent = False, get_embed_latent=False):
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
        pred = self.forward_decoder(latent)   # [N, L, p*p*C]
        loss = self.forward_loss(imgs, pred)
        if get_latent:
            return pred, latent
        return loss, pred
    
    def _load_weights(self, state_dict_path):
        state_dict = torch.load(state_dict_path, map_location="cpu", weights_only=True)
        if "model_state" in state_dict and isinstance(state_dict["model_state"], dict):
            state_dict = state_dict["model_state"]
        if self.with_decoder:
            # Full model → load everything
            self.load_state_dict(state_dict, strict=True)
        else:
            # Encoder-only → filter out decoder weights
            enc_sd = {}
            for k, v in state_dict.items():
                if k.startswith((
                    "patch_embed.",
                    "pos_embed",
                    "cls_token",
                    "blocks.",
                    "norm."
                )):
                    enc_sd[k] = v

            self.load_state_dict(enc_sd, strict=True)
        print('Loaded weights from checkpoint:', state_dict_path)




from types import MethodType
import torch

def enable_attn_capture(model, block_i: int):
    """
    Monkey-patch timm Attention.forward in block_i to store:
      model.blocks[block_i].attn.last_attn  # [B, H, T, T]
    This is the *pure softmax* attention (pre-dropout), with gradients.
    """
    attn = model.blocks[block_i].attn  # timm.models.vision_transformer.Attention
    # print('is attn.fused_attn:', attn.fused_attn)
    # print(inspect.getsource(attn.forward))
    def forward_with_capture(self, x):
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) # [3, B, H, N, Hd] 
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        self.last_attn = attn 
        attn = self.attn_drop(attn)
        x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

    attn.forward = MethodType(forward_with_capture, attn)
    return model


if __name__ == "__main__":
    device ="cuda:0"
    imgs = torch.rand(1, 3, 224, 224).to(device)
    print("Input images:", imgs.shape)
    model = VisionTransformerAutoencoder(
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        decoder_embed_dim=512,
        decoder_depth=8,
        decoder_num_heads=16,
        norm_pix_loss=False,
        use_cls_token=True,
        with_decoder=False
    ).to(device)
    with torch.no_grad():
        latent = model(imgs)
        print("Latent shape:", latent.shape)
    # i = 0  # block index you want
    # enable_attn_capture(model, i)
    # print(model)
    # print('attention:', model.blocks[0].attn)
    # num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print(f"Trainable parameters: {num_params:,}")
    # with torch.no_grad():
    # loss, pred = model(imgs)
    # attention stored during forward of block i:
    # j = 1
    # attn_full = model.blocks[i].attn.last_attn   # [B, H, T, T]
    # patch->patch (drop CLS row/col)
    # attn_patch2patch = attn_full[:, j, 1:, 1:]   # [B, L, L] where L=14*14=196
    # print(attn_full.shape)
    # print(attn_patch2patch.shape)
    # print(attn_patch2patch)

    # print("Loss:", loss.item())
    # print("Pred patches:", pred.shape)
    # recon = model.unpatchify(pred)
    # print(summary(model, input_size=(8, 3, 224, 224)))

    # print("Reconstructed images:", recon.shape)


