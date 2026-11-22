"""Framewise U-JiT detail path around the pretrained video transformer."""

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from util.model_util import VisionRotaryEmbeddingFast
from .vit_vid import JiTBlock, JiTViD


class DetailPath(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        if trunk.patch_size % 2 or trunk.input_size % trunk.patch_size:
            raise ValueError(
                "U-JiT requires an even coarse patch size dividing the crop size"
            )
        self.patch_size = trunk.patch_size // 2
        width = trunk.hidden_size // 2
        # Preserve the coarse per-head rotary dimension where possible.
        heads = max(1, trunk.num_heads // 2)
        if width % heads or (width // heads) % 4:
            raise ValueError("Fine attention head width must be divisible by four")
        self.window = min(8, trunk.input_size // self.patch_size)
        self.rope = VisionRotaryEmbeddingFast(width // heads // 2, self.window)
        self.embed = nn.Conv2d(
            trunk.in_channels, width, self.patch_size, self.patch_size
        )
        self.condition = nn.Linear(trunk.hidden_size, width)
        self.encoder = nn.ModuleList(JiTBlock(width, heads) for _ in range(2))
        self.decoder = nn.ModuleList(JiTBlock(width, heads) for _ in range(2))
        self.merge = nn.Linear(4 * width, trunk.hidden_size)
        self.expand = nn.Linear(trunk.hidden_size, 4 * width)
        self.skip = nn.Linear(width, width)
        self.predict = nn.Linear(width, self.patch_size**2 * trunk.out_channels)
        for projection in (self.merge, self.predict):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.register_buffer("training_updates", torch.zeros((), dtype=torch.long))

    def _windows(self, grid, condition, blocks):
        n, h, w, _ = grid.shape
        tile = self.window
        pad = (0, 0, 0, -w % tile, 0, -h % tile)
        tiles = rearrange(
            F.pad(grid, pad), "n (h i) (w j) d -> (n h w) (i j) d", i=tile, j=tile
        )
        valid = grid.new_ones((1, h, w, 1), dtype=torch.bool)
        mask = rearrange(
            F.pad(valid, pad), "1 (h i) (w j) 1 -> (h w) 1 1 (i j)", i=tile, j=tile
        )
        cond = condition.repeat_interleave(mask.shape[0], dim=0)
        mask = mask.repeat(n, 1, 1, 1)
        for block in blocks:
            tiles = block(tiles, cond, self.rope, mask)
        grid = rearrange(
            tiles,
            "(n h w) (i j) d -> n (h i) (w j) d",
            n=n,
            h=(h + tile - 1) // tile,
            i=tile,
            j=tile,
        )
        return grid[:, :h, :w]

    def encode(self, frames, c):
        grid = self.embed(frames).permute(0, 2, 3, 1)
        fine = self._windows(grid, self.condition(c), self.encoder)
        merged = rearrange(fine, "n (h i) (w j) d -> n (h w) (i j d)", i=2, j=2)
        return self.merge(merged), fine

    def decode(self, features, fine, c):
        expanded = rearrange(
            self.expand(features),
            "n (h w) (i j d) -> n (h i) (w j) d",
            h=fine.shape[1] // 2,
            i=2,
            j=2,
        )
        grid = self._windows(
            expanded + self.skip(fine), self.condition(c), self.decoder
        )
        return self.predict(grid.flatten(1, 2))


class JiTViDDetail(JiTViD):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.detail = DetailPath(self)
