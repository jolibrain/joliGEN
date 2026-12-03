"""Three-level pixel-space U-JiT with joint attention over short video windows."""

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange

from util.model_util import RMSNorm, VisionRotaryEmbeddingFast
from .vit_vid import Attention, SwiGLUFFN, VideoConditioning


def pack(grid, factor):
    return rearrange(grid, "b f (h i) (w j) d -> b f h w (i j d)", i=factor, j=factor)


def unpack(grid, factor):
    return rearrange(grid, "b f h w (i j d) -> b f (h i) (w j) d", i=factor, j=factor)


class JointAttention(nn.Module):
    """Apply spatial RoPE independently per frame, then attend over all frames."""

    def __init__(self, width, heads, side, prefix=0):
        super().__init__()
        self.attention = Attention(width, heads)
        self.rope = VisionRotaryEmbeddingFast(
            width // heads // 2, side, num_cls_token=prefix
        )

    def forward(self, tokens, mask=None):
        b, f, n, d = tokens.shape

        def spatial_rope(x):
            return self.rope(x.unflatten(2, (f, n))).flatten(2, 3)

        return self.attention(
            tokens.reshape(b, f * n, d), spatial_rope, mask, use_sdpa=True
        ).reshape(b, f, n, d)


class WindowAttention(nn.Module):
    """Local video attention; the fine level compresses only its attention branch."""

    def __init__(self, width, attn_width, compression, tile):
        super().__init__()
        self.factor = compression
        self.tile = tile
        self.compress = (
            nn.Linear(width * compression**2, attn_width)
            if compression > 1
            else nn.Identity()
        )
        self.expand = (
            nn.Linear(attn_width, width * compression**2)
            if compression > 1
            else nn.Identity()
        )
        self.joint = JointAttention(attn_width, attn_width // 32, tile)

    def forward(self, x):
        x = self.compress(pack(x, self.factor))
        b, f, h, w, _ = x.shape
        t = self.tile
        pad = (0, 0, 0, -w % t, 0, -h % t)
        layout = "b f (h i) (w j) d -> (b h w) f (i j) d"
        mask = None
        if h % t or w % t:
            valid = F.pad(x.new_ones((1, 1, h, w, 1), dtype=torch.bool), pad)
            valid = rearrange(valid, layout, i=t, j=t)
            mask = valid.repeat(b, f, 1, 1).reshape(-1, 1, 1, f * t * t)
            x = F.pad(x, pad)
        tiles = self.joint(rearrange(x, layout, i=t, j=t), mask)
        grid = rearrange(
            tiles,
            "(b h w) f (i j) d -> b f (h i) (w j) d",
            b=b,
            h=x.shape[2] // t,
            i=t,
            j=t,
        )
        return unpack(self.expand(grid[:, :, :h, :w]), self.factor)


class VideoBlock(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.attention = attention
        self.norm1 = RMSNorm(width)
        self.norm2 = RMSNorm(width)
        self.mlp = SwiGLUFFN(width, 4 * width)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, condition):
        # Broadcast only over spatial axes, preserving each frame's noise level.
        c = self.modulation(condition).reshape(
            *condition.shape[:2], *([1] * (x.ndim - 3)), -1
        )
        shift, scale, gate, shift2, scale2, gate2 = c.chunk(6, dim=-1)
        x = x + gate * self.attention(self.norm1(x) * (1 + scale) + shift)
        return x + gate2 * self.mlp(self.norm2(x) * (1 + scale2) + shift2)


class OuterLevel(nn.Module):
    def __init__(self, width, next_width, factor, attention_width, compression, tile):
        super().__init__()

        def blocks():
            return nn.ModuleList(
                VideoBlock(
                    width, WindowAttention(width, attention_width, compression, tile)
                )
                for _ in range(2)
            )

        self.encoder = blocks()
        self.decoder = blocks()
        self.merge = nn.Linear(factor**2 * width, next_width)
        self.expand = nn.Linear(next_width, factor**2 * width)
        self.skip = nn.Linear(width, width)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        self.condition = nn.Linear(768, width)
        self.factor = factor

    def encode(self, grid, c):
        for block in self.encoder:
            grid = block(grid, c)
        return self.merge(pack(grid, self.factor)), grid

    def decode(self, coarse, skip, c):
        grid = unpack(self.expand(coarse), self.factor) + self.skip(skip)
        for block in self.decoder:
            grid = block(grid, c)
        return grid


class NativeUJiT(VideoConditioning):
    def __init__(
        self,
        input_size,
        in_channels,
        out_channels,
        num_classes=1,
        mask_prediction=False,
        mask_size_conditioning=False,
        temporal_frame_step_conditioning=False,
        global_context_mode="none",
        global_context_size=128,
        object_ref_num_images=0,
        object_ref_size=64,
        cond_embed_dim=256,
    ):
        super().__init__()
        if input_size % 16 or input_size < 16:
            raise ValueError("ujit_vid needs a square crop divisible by 16")
        self.input_size = input_size
        self.in_channels = in_channels
        self.out_channel = self.out_channels = out_channels
        self.num_classes = num_classes
        self.cond_embed_dim = cond_embed_dim
        self._init_conditioning(
            768,
            num_classes,
            16,
            128,
            mask_size_conditioning,
            mask_prediction,
            temporal_frame_step_conditioning,
            global_context_mode,
            global_context_size,
            object_ref_num_images,
            object_ref_size,
        )
        self._init_context_positions(768)
        self.embed = nn.Linear(4 * in_channels, 32)
        self.frame_position = nn.Parameter(torch.randn(2, 768) * 0.02)
        # Make frame order available to the spatial signal as well as to AdaLN.
        self.fine_position = nn.Linear(768, 32)
        tile = min(8, input_size // 8)
        self.fine = OuterLevel(32, 192, 4, 128, 4, tile)
        self.middle = OuterLevel(192, 768, 2, 192, 1, tile)
        prefix = self.global_context_tokens_per_frame + self.object_ref_token_count
        self.trunk = nn.ModuleList(
            VideoBlock(768, JointAttention(768, 12, input_size // 16, prefix))
            for _ in range(8)
        )
        self.final_norm = RMSNorm(32)
        self.rgb_head = nn.Linear(32, 4 * out_channels)
        self.mask_head = nn.Linear(32, 4) if mask_prediction else None

    def forward(
        self,
        x,
        t,
        y,
        mask_size_cond=None,
        mask_precision_mode=None,
        mask_precision_severity=None,
        temporal_frame_step=None,
        global_context=None,
        object_refs=None,
    ):
        b, f, _, h, w = x.shape
        if f not in (1, 2) or (h, w) != (self.input_size, self.input_size):
            raise ValueError(
                "ujit_vid expects one or two frames at the configured crop size"
            )
        c, _, context, refs = self._condition_frames(
            b,
            f,
            x,
            t,
            y,
            mask_size_cond,
            mask_precision_mode,
            mask_precision_severity,
            temporal_frame_step,
            global_context,
            object_refs,
        )
        position = self.frame_position[:f]
        c = c.reshape(b, f, -1) + position
        fine_c, middle_c = self.fine.condition(c), self.middle.condition(c)
        grid = (
            self.embed(pack(x.permute(0, 1, 3, 4, 2), 2))
            + self.fine_position(position)[:, None, None, :]
        )
        grid, fine_skip = self.fine.encode(grid, fine_c)
        grid, middle_skip = self.middle.encode(grid, middle_c)
        side = grid.shape[2]
        tokens = grid.flatten(2, 3) + position[:, None, :]
        prefix = [
            p.reshape(b, f, -1, 768) + position[:, None, :]
            for p in (context, refs)
            if p is not None
        ]
        tokens = torch.cat([*prefix, tokens], dim=2)
        for block in self.trunk:
            tokens = block(tokens, c)
        grid = tokens[:, :, -(side**2) :].reshape_as(grid)
        grid = self.middle.decode(grid, middle_skip, middle_c)
        features = self.final_norm(self.fine.decode(grid, fine_skip, fine_c))

        def pixels(head):
            return unpack(head(features), 2).permute(0, 1, 4, 2, 3).contiguous()

        rgb = pixels(self.rgb_head)
        return (rgb, pixels(self.mask_head)) if self.mask_head is not None else rgb
