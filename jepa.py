"""A small I-JEPA (Image Joint-Embedding Predictive Architecture).

The context encoder sees part of an image. From that, the predictor guesses the
*embeddings* (not pixels) of hidden blocks. The guesses are scored against the
target encoder, a slow moving average of the context encoder.
Reference: Assran et al., 2023, arXiv:2301.08243.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_2d(dim, grid):
    """Fixed 2D sine/cosine position embedding, shape (grid*grid, dim)."""
    assert dim % 4 == 0, "embedding dim must be divisible by 4"
    omega = 1.0 / 10000 ** (torch.arange(dim // 4).float() / (dim // 4))
    ys, xs = torch.meshgrid(
        torch.arange(grid).float(), torch.arange(grid).float(), indexing="ij"
    )
    y = ys.flatten()[:, None] * omega
    x = xs.flatten()[:, None] * omega
    return torch.cat([y.sin(), y.cos(), x.sin(), x.cos()], dim=1)


def take(x, idx):
    """Pick tokens: x (B, N, D), idx (B, K) -> (B, K, D)."""
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, "embedding dim must be divisible by heads"
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.norm2(x))


def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        nn.init.zeros_(m.bias)


class Encoder(nn.Module):
    """Vision transformer without a class token."""

    def __init__(self, img_size, patch, dim, depth, heads):
        super().__init__()
        assert img_size % patch == 0, "image size must be divisible by patch size"
        self.grid = img_size // patch
        self.patch_embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.register_buffer("pos", sincos_2d(dim, self.grid), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.apply(init_weights)

    def forward(self, imgs, keep=None):
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos
        if keep is not None:
            x = take(x, keep)  # hidden patches never enter the encoder
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Predictor(nn.Module):
    """Narrow transformer that fills in embeddings at the target positions."""

    def __init__(self, grid, enc_dim, dim, depth, heads):
        super().__init__()
        self.embed = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer("pos", sincos_2d(dim, grid), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, enc_dim)
        self.apply(init_weights)

    def forward(self, ctx, ctx_idx, tgt_idx):
        B, M, K = tgt_idx.shape
        ctx = self.embed(ctx) + self.pos[ctx_idx]
        # Each target block is predicted independently of the others.
        ctx = ctx.repeat_interleave(M, dim=0)
        queries = self.mask_token + self.pos[tgt_idx.reshape(B * M, K)]
        x = torch.cat([ctx, queries], dim=1)
        for block in self.blocks:
            x = block(x)
        return self.out(self.norm(x[:, -K:])).reshape(B, M, K, -1)


class IJEPA(nn.Module):
    def __init__(self, img_size=32, patch=4, dim=192, depth=6, heads=3,
                 pred_dim=96, pred_depth=3):
        super().__init__()
        self.config = dict(img_size=img_size, patch=patch, dim=dim, depth=depth,
                           heads=heads, pred_dim=pred_dim, pred_depth=pred_depth)
        self.encoder = Encoder(img_size, patch, dim, depth, heads)
        self.predictor = Predictor(self.encoder.grid, dim, pred_dim, pred_depth, heads)
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)

    def forward(self, imgs, ctx_idx, tgt_idx):
        """Returns (loss, spread). A spread falling to ~0 means collapse."""
        B, M, K = tgt_idx.shape
        with torch.no_grad():
            full = self.target(imgs)
            # Variation between images; if all embeddings are equal this is 0.
            spread = full.float().mean(1).std(0).mean() if B > 1 else full.new_zeros(())
            full = F.layer_norm(full, (full.size(-1),))
            goal = take(full, tgt_idx.reshape(B, M * K)).reshape(B, M, K, -1)
        pred = self.predictor(self.encoder(imgs, ctx_idx), ctx_idx, tgt_idx)
        return F.smooth_l1_loss(pred.float(), goal.float()), spread

    @torch.no_grad()
    def update_target(self, momentum):
        for t, s in zip(self.target.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1 - momentum)


def _block_size(grid, scale, aspect):
    area = grid * grid * torch.empty(1).uniform_(*scale).item()
    ratio = math.exp(
        torch.empty(1).uniform_(math.log(aspect[0]), math.log(aspect[1])).item()
    )
    h = min(grid, max(1, round(math.sqrt(area * ratio))))
    w = min(grid, max(1, round(math.sqrt(area / ratio))))
    return h, w


def _place(grid, h, w):
    top = torch.randint(0, grid - h + 1, (1,)).item()
    left = torch.randint(0, grid - w + 1, (1,)).item()
    mask = torch.zeros(grid, grid, dtype=torch.bool)
    mask[top:top + h, left:left + w] = True
    return mask.flatten()


def sample_masks(batch, grid, n_targets=4):
    """I-JEPA multi-block masking.

    Returns context indices (B, Kc) and target indices (B, n_targets, Kt).
    Block shapes are shared by the batch so indices stack; positions are not.
    """
    assert grid >= 4, "need at least a 4x4 patch grid"
    th, tw = _block_size(grid, (0.15, 0.20), (0.75, 1.5))
    ch, cw = _block_size(grid, (0.85, 1.0), (1.0, 1.0))
    min_keep = max(1, grid * grid // 6)
    contexts, targets = [], []
    for _ in range(batch):
        while True:
            blocks = [_place(grid, th, tw) for _ in range(n_targets)]
            visible = _place(grid, ch, cw) & ~torch.stack(blocks).any(0)
            if visible.sum() >= min_keep:
                break
        contexts.append(visible.nonzero().flatten())
        targets.append(torch.stack([b.nonzero().flatten() for b in blocks]))
    k = min(len(c) for c in contexts)
    contexts = [c[torch.randperm(len(c))[:k]] for c in contexts]
    return torch.stack(contexts), torch.stack(targets)
