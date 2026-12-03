# --------------------------------------------------------
# JiTVideo (pretrained JiT backbone) + MotionModule at LAST layer
# --------------------------------------------------------
# - Input  : x (B, F, C, H, W)
# - Output : out (B, F, C, H, W)
# --------------------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm
from einops import rearrange, repeat
import numpy as np
from models.modules.unet_generator_attn.unet_attn_utils import zero_module
from .vit_vid_per_layer_motion import MotionModule as SharedMotionModule
from util.b2b_context import (
    b2b_global_context_adaln_enabled,
    b2b_global_context_enabled,
    b2b_global_context_tokens_enabled,
)

# ============================================================
# Helpers
# ============================================================


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(
        query.size(0), 1, L, S, dtype=query.dtype, device=query.device
    )

    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value


# ============================================================
# Patch Embedding
# ============================================================


class BottleneckPatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        pca_dim=768,
        embed_dim=768,
        bias=True,
    ):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj1 = nn.Conv2d(
            in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False
        )
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert (
            H == self.img_size[0] and W == self.img_size[1]
        ), f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


# ============================================================
# Conditioning Embeddings
# ============================================================


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """

    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


class GlobalContextEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        mid_channels = min(256, max(64, hidden_size // 4))
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, mid_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, mid_channels),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.proj = nn.Sequential(
            nn.Linear(mid_channels, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, x):
        return self.proj(self.net(x))


# ============================================================
# JiT Attention / MLP blocks
# ============================================================


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=True,
        qk_norm=True,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope, window_mask=None, use_sdpa=False):
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = (
            qkv[0],
            qkv[1],
            qkv[2],
        )  # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)

        dropout = self.attn_drop.p if self.training else 0.0
        if window_mask is None and not use_sdpa:
            x = scaled_dot_product_attention(q, k, v, dropout_p=dropout)
        else:
            x = F.scaled_dot_product_attention(
                q, k, v, attn_mask=window_mask, dropout_p=dropout
            )

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, drop=0.0, bias=True) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class JiTBlock(nn.Module):
    def __init__(
        self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(
            hidden_size,
            num_heads=num_heads,
            qkv_bias=True,
            qk_norm=True,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
        )
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c, feat_rope=None, window_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), feat_rope, window_mask
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class FinalLayer(nn.Module):
    """
    The final layer of JiT.
    """

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = self.norm_final(x)
        x = modulate(x, shift, scale)
        x = self.linear(x)
        return x


# ============================================================
# MotionModule (AnimateDiff)
# ============================================================


class MotionModule(nn.Module):
    def __init__(
        self,
        in_channels,
        num_attention_heads=8,
        num_transformer_block=2,
        attention_block_types=("Temporal_Self", "Temporal_Self"),
        temporal_position_encoding=False,
        temporal_position_encoding_max_len=25,
        temporal_attention_dim_div=1,
        zero_initialize=True,
    ):
        super().__init__()

        self.temporal_transformer = TemporalTransformer3DModel(
            in_channels=in_channels,
            num_attention_heads=num_attention_heads,
            attention_head_dim=in_channels
            // num_attention_heads
            // temporal_attention_dim_div,
            num_layers=num_transformer_block,
            attention_block_types=attention_block_types,
            temporal_position_encoding=temporal_position_encoding,
            temporal_position_encoding_max_len=temporal_position_encoding_max_len,
        )
        if zero_initialize:
            self.temporal_transformer.proj_out = zero_module(
                self.temporal_transformer.proj_out
            )

    def forward(
        self,
        input_tensor,
        temb=None,
    ):
        hidden_states = input_tensor
        hidden_states = self.temporal_transformer(hidden_states)

        output = hidden_states
        return output


class TemporalTransformer3DModel(nn.Module):
    def __init__(
        self,
        in_channels,
        num_attention_heads,
        attention_head_dim,
        num_layers,
        attention_block_types=(
            "Temporal_Self",
            "Temporal_Self",
        ),
        dropout=0.0,
        norm_num_groups=32,
        activation_fn="geglu",
        attention_bias=False,
        temporal_position_encoding=False,
        temporal_position_encoding_max_len=25,
    ):
        super().__init__()

        inner_dim = num_attention_heads * attention_head_dim

        self.norm = torch.nn.GroupNorm(
            num_groups=norm_num_groups, num_channels=in_channels, eps=1e-6, affine=True
        )
        self.proj_in = nn.Linear(in_channels, inner_dim)

        self.transformer_blocks = nn.ModuleList(
            [
                TemporalTransformerBlock(
                    dim=inner_dim,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    attention_block_types=attention_block_types,
                    dropout=dropout,
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    temporal_position_encoding=temporal_position_encoding,
                    temporal_position_encoding_max_len=temporal_position_encoding_max_len,
                )
                for d in range(num_layers)
            ]
        )
        self.proj_out = nn.Linear(inner_dim, in_channels)

    def forward(self, hidden_states):
        assert (
            hidden_states.dim() == 5
        ), f"Expected hidden_states to have ndim=5, but got ndim={hidden_states.dim()}."
        video_length = hidden_states.shape[1]
        hidden_states = rearrange(hidden_states, "b f c h w -> (b f) c h w")

        batch, channel, height, weight = hidden_states.shape
        residual = hidden_states

        hidden_states = self.norm(hidden_states)
        inner_dim = hidden_states.shape[1]
        hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(
            batch, height * weight, inner_dim
        )
        hidden_states = self.proj_in(hidden_states)

        # Transformer Blocks
        for block in self.transformer_blocks:
            hidden_states = block(
                hidden_states,
                video_length=video_length,
            )

        # output
        hidden_states = self.proj_out(hidden_states)
        hidden_states = (
            hidden_states.reshape(batch, height, weight, inner_dim)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        output = hidden_states + residual
        output = rearrange(output, "(b f) c h w -> b f c h w", f=video_length)

        return output


class TemporalTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_attention_heads,
        attention_head_dim,
        attention_block_types=(
            "Temporal_Self",
            "Temporal_Self",
        ),
        dropout=0.0,
        activation_fn="geglu",
        attention_bias=False,
        temporal_position_encoding=False,
        temporal_position_encoding_max_len=25,
    ):
        super().__init__()
        attention_blocks = []
        norms = []

        for block_name in attention_block_types:
            attention_blocks.append(
                VersatileAttention(
                    attention_mode=block_name.split("_")[0],
                    query_dim=dim,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    dropout=dropout,
                    bias=attention_bias,
                    temporal_position_encoding=temporal_position_encoding,
                    temporal_position_encoding_max_len=temporal_position_encoding_max_len,
                )
            )
            norms.append(nn.LayerNorm(dim))
        self.attention_blocks = nn.ModuleList(attention_blocks)
        self.norms = nn.ModuleList(norms)

        self.ff = FeedForward(dim, dropout=dropout, activation_fn=activation_fn)
        self.ff_norm = nn.LayerNorm(dim)

    def forward(
        self,
        hidden_states,
        video_length=None,
    ):
        for attention_block, norm in zip(self.attention_blocks, self.norms):
            norm_hidden_states = norm(hidden_states)
            hidden_states = (
                attention_block(
                    norm_hidden_states,
                    video_length=video_length,
                )
                + hidden_states
            )

        hidden_states = self.ff(self.ff_norm(hidden_states)) + hidden_states

        output = hidden_states
        return output


class CrossAttention(nn.Module):
    r"""
    A cross attention layer.

    Parameters:
        query_dim (`int`): The number of channels in the query.
        cross_attention_dim (`int`, *optional*):
            The number of channels in the encoder_hidden_states. If not given, defaults to `query_dim`.
        heads (`int`,  *optional*, defaults to 8): The number of heads to use for multi-head attention.
        dim_head (`int`,  *optional*, defaults to 64): The number of channels in each head.
        dropout (`float`, *optional*, defaults to 0.0): The dropout probability to use.
        bias (`bool`, *optional*, defaults to False):
            Set to `True` for the query, key, and value linear layers to contain a bias parameter.
    """

    def __init__(
        self,
        query_dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        bias=False,
    ):
        super().__init__()
        inner_dim = dim_head * heads

        self.scale = dim_head**-0.5

        self.heads = heads
        self.group_norm = None
        self.to_q = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_k = nn.Linear(query_dim, inner_dim, bias=bias)
        self.to_v = nn.Linear(query_dim, inner_dim, bias=bias)

        self.to_out = nn.ModuleList([])
        self.to_out.append(nn.Linear(inner_dim, query_dim))
        self.to_out.append(nn.Dropout(dropout))

    def reshape_heads_to_batch_dim(self, tensor):
        batch_size, seq_len, dim = tensor.shape
        head_size = self.heads
        tensor = tensor.reshape(batch_size, seq_len, head_size, dim // head_size)
        tensor = tensor.permute(0, 2, 1, 3).reshape(
            batch_size * head_size, seq_len, dim // head_size
        )
        return tensor

    def reshape_batch_dim_to_heads(self, tensor):
        batch_size, seq_len, dim = tensor.shape
        head_size = self.heads
        tensor = tensor.reshape(batch_size // head_size, head_size, seq_len, dim)
        tensor = tensor.permute(0, 2, 1, 3).reshape(
            batch_size // head_size, seq_len, dim * head_size
        )
        return tensor

    def _attention(self, query, key, value):

        attention_scores = torch.baddbmm(
            torch.empty(
                query.shape[0],
                query.shape[1],
                key.shape[1],
                dtype=torch.float32,  # dtype=query.dtype,
                device=query.device,
            ),
            query.float(),  # query,
            key.float().transpose(-1, -2),  # key.transpose(-1, -2),
            beta=0,
            alpha=self.scale,
        )

        attention_probs = attention_scores.softmax(dim=-1).to(value.dtype)

        # compute attention output
        hidden_states = torch.bmm(attention_probs, value)

        # reshape hidden_states
        hidden_states = self.reshape_batch_dim_to_heads(hidden_states)
        return hidden_states


class FeedForward(nn.Module):
    r"""
    A feed-forward layer.

    Parameters:
        dim (`int`): The number of channels in the input.
        dim_out (`int`, *optional*): The number of channels in the output. If not given, defaults to `dim`.
        mult (`int`, *optional*, defaults to 4): The multiplier to use for the hidden dimension.
        dropout (`float`, *optional*, defaults to 0.0): The dropout probability to use.
        activation_fn (`str`, *optional*, defaults to `"geglu"`): Activation function to be used in feed-forward.
    """

    def __init__(
        self,
        dim: int,
        mult: int = 4,
        dropout: float = 0.0,
        activation_fn: str = "geglu",
    ):
        super().__init__()
        inner_dim = int(dim * mult)

        act_fn = GEGLU(dim, inner_dim)

        self.net = nn.ModuleList([])
        # project in
        self.net.append(act_fn)
        # project dropout
        self.net.append(nn.Dropout(dropout))
        # project out
        self.net.append(nn.Linear(inner_dim, dim))

    def forward(self, hidden_states):
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


# feedforward
class GEGLU(nn.Module):
    r"""
    A variant of the gated linear unit activation function from https://arxiv.org/abs/2002.05202.

    Parameters:
        dim_in (`int`): The number of channels in the input.
        dim_out (`int`): The number of channels in the output.
    """

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def gelu(self, gate):
        if gate.device.type != "mps":
            return F.gelu(gate)
        # mps: gelu is not implemented for float16
        return F.gelu(gate.to(dtype=torch.float32)).to(dtype=gate.dtype)

    def forward(self, hidden_states):
        hidden_states, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return hidden_states * self.gelu(gate)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.0, max_len=25):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class VersatileAttention(CrossAttention):
    def __init__(
        self,
        attention_mode=None,
        temporal_position_encoding=False,
        temporal_position_encoding_max_len=25,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert attention_mode == "Temporal"
        self.attention_mode = attention_mode
        self.pos_encoder = (
            PositionalEncoding(
                kwargs["query_dim"],
                dropout=0.0,
                max_len=temporal_position_encoding_max_len,
            )
            if (temporal_position_encoding and attention_mode == "Temporal")
            else None
        )

    def forward(
        self,
        hidden_states,
        video_length=None,
    ):
        batch_size, sequence_length, _ = hidden_states.shape

        if self.attention_mode == "Temporal":
            d = hidden_states.shape[1]
            hidden_states = rearrange(
                hidden_states, "(b f) d c -> (b d) f c", f=video_length
            )
            if self.pos_encoder is not None:
                hidden_states = self.pos_encoder(hidden_states)
        else:
            raise NotImplementedError

        query = self.to_q(hidden_states)
        dim = query.shape[-1]
        query = self.reshape_heads_to_batch_dim(query)

        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        key = self.reshape_heads_to_batch_dim(key)
        value = self.reshape_heads_to_batch_dim(value)

        hidden_states = self._attention(query, key, value)

        # linear proj
        hidden_states = self.to_out[0](hidden_states)

        # dropout
        hidden_states = self.to_out[1](hidden_states)

        hidden_states = rearrange(hidden_states, "(b d) f c -> (b f) d c", d=d)

        return hidden_states


# ============================================================
#  JiT Video (B,F,C,H,W) + MotionModule at last token layer
# ============================================================


class VideoConditioning(nn.Module):
    """Shared per-frame B2B conditioning, with checkpoint-compatible module names."""

    def _init_conditioning(
        self,
        hidden_size,
        num_classes,
        patch_size,
        bottleneck_dim,
        mask_size_conditioning,
        mask_prediction,
        temporal_frame_step_conditioning,
        global_context_mode,
        global_context_size,
        object_ref_num_images,
        object_ref_size,
    ):
        if object_ref_num_images < 0:
            raise ValueError("object_ref_num_images must be >= 0")
        if object_ref_num_images > 0 and object_ref_size % patch_size != 0:
            raise ValueError("object_ref_size must be divisible by patch_size")
        if global_context_size % patch_size != 0 and b2b_global_context_tokens_enabled(
            global_context_mode
        ):
            raise ValueError("global_context_size must be divisible by patch_size")
        self.mask_size_conditioning = mask_size_conditioning
        self.mask_prediction = mask_prediction
        self.temporal_frame_step_conditioning = temporal_frame_step_conditioning
        self.global_context_mode = global_context_mode
        self.global_context_conditioning = b2b_global_context_enabled(
            global_context_mode
        )
        self.global_context_size = global_context_size
        self.global_context_tokens_per_frame = (
            (self.global_context_size // patch_size) ** 2
            if b2b_global_context_tokens_enabled(global_context_mode)
            else 0
        )
        self.object_ref_num_images = int(object_ref_num_images)
        self.object_ref_size = int(object_ref_size)
        self.object_ref_tokens_per_image = (
            (self.object_ref_size // patch_size) ** 2
            if self.object_ref_num_images > 0
            else 0
        )
        self.object_ref_token_count = (
            self.object_ref_num_images * self.object_ref_tokens_per_image
        )

        # time and class embed as input c
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.mask_size_embedder = (
            nn.Sequential(
                nn.Linear(6, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            if mask_size_conditioning
            else None
        )
        self.mask_precision_mode_embedder = (
            nn.Embedding(3, hidden_size) if mask_prediction else None
        )
        self.mask_precision_severity_embedder = (
            nn.Sequential(
                nn.Linear(1, hidden_size),
                nn.SiLU(),
                nn.Linear(hidden_size, hidden_size),
            )
            if mask_prediction
            else None
        )
        self.temporal_frame_step_embedder = (
            TimestepEmbedder(hidden_size) if temporal_frame_step_conditioning else None
        )
        self.global_context_encoder = (
            GlobalContextEncoder(hidden_size)
            if b2b_global_context_adaln_enabled(global_context_mode)
            else None
        )
        self.global_context_embedder = (
            BottleneckPatchEmbed(
                self.global_context_size,
                patch_size,
                3,
                bottleneck_dim,
                hidden_size,
                bias=True,
            )
            if b2b_global_context_tokens_enabled(global_context_mode)
            else None
        )
        self.object_ref_embedder = (
            BottleneckPatchEmbed(
                self.object_ref_size,
                patch_size,
                3,
                bottleneck_dim,
                hidden_size,
                bias=True,
            )
            if self.object_ref_num_images > 0
            else None
        )

    def _init_context_positions(self, hidden_size):
        if self.global_context_tokens_per_frame > 0:
            self.global_context_posemb = nn.Parameter(
                torch.zeros(1, self.global_context_tokens_per_frame, hidden_size),
                requires_grad=True,
            )
            self.global_context_type_embed = nn.Parameter(
                torch.zeros(1, 1, hidden_size), requires_grad=True
            )
            torch.nn.init.normal_(self.global_context_posemb, std=0.02)
            torch.nn.init.normal_(self.global_context_type_embed, std=0.02)
        if self.object_ref_token_count > 0:
            self.object_ref_posemb = nn.Parameter(
                torch.zeros(1, self.object_ref_token_count, hidden_size),
                requires_grad=True,
            )
            self.object_ref_type_embed = nn.Parameter(
                torch.zeros(1, 1, hidden_size), requires_grad=True
            )
            torch.nn.init.normal_(self.object_ref_posemb, std=0.02)
            torch.nn.init.normal_(self.object_ref_type_embed, std=0.02)

    def _mask_size_embedding(self, B, F, c, mask_size_cond):
        if self.mask_size_embedder is None:
            return c
        if mask_size_cond is None:
            mask_size_cond = torch.zeros(B * F, 6, device=c.device, dtype=c.dtype)
        else:
            if mask_size_cond.ndim == 2 and mask_size_cond.shape == (B, 6):
                mask_size_cond = repeat(mask_size_cond, "b d -> (b f) d", f=F)
            elif mask_size_cond.ndim == 3 and mask_size_cond.shape == (B, F, 6):
                mask_size_cond = rearrange(mask_size_cond, "b f d -> (b f) d")
            elif mask_size_cond.ndim == 2 and mask_size_cond.shape == (B * F, 6):
                pass
            else:
                raise RuntimeError(
                    "Expected mask_size_cond shape "
                    f"{(B, 6)}, {(B, F, 6)}, or {(B * F, 6)}, "
                    f"got {tuple(mask_size_cond.shape)}"
                )
            mask_size_cond = mask_size_cond.to(device=c.device, dtype=c.dtype)
        return c + self.mask_size_embedder(mask_size_cond)

    def _mask_precision_embedding(self, B, F, c, mode, severity):
        if self.mask_precision_mode_embedder is None:
            return c

        def flatten_condition(value, default, dtype):
            if value is None:
                return torch.full((B * F,), default, device=c.device, dtype=dtype)
            value = value.to(device=c.device, dtype=dtype)
            if value.numel() == B:
                value = repeat(value.reshape(B), "b -> (b f)", f=F)
            elif value.numel() == B * F:
                value = value.reshape(B * F)
            else:
                raise RuntimeError(
                    "mask precision conditioning must match video batch or frames"
                )
            return value

        mode = flatten_condition(mode, 0, torch.long)
        severity = flatten_condition(severity, 0.0, c.dtype).unsqueeze(1)
        return (
            c
            + self.mask_precision_mode_embedder(mode)
            + self.mask_precision_severity_embedder(severity)
        )

    def _temporal_frame_step_embedding(self, B, F, c, temporal_frame_step):
        if self.temporal_frame_step_embedder is None:
            return c
        if temporal_frame_step is None:
            temporal_frame_step = torch.zeros(B * F, device=c.device, dtype=c.dtype)
        elif not torch.is_tensor(temporal_frame_step):
            temporal_frame_step = torch.as_tensor(temporal_frame_step)

        temporal_frame_step = temporal_frame_step.to(device=c.device)
        if temporal_frame_step.ndim == 0:
            temporal_frame_step = temporal_frame_step.reshape(1).expand(B * F)
        elif temporal_frame_step.ndim == 1:
            if temporal_frame_step.shape[0] == B:
                temporal_frame_step = repeat(temporal_frame_step, "b -> (b f)", f=F)
            elif temporal_frame_step.shape[0] == B * F:
                pass
            else:
                raise RuntimeError(
                    "Expected temporal_frame_step shape "
                    f"{(B,)}, {(B, 1)}, {(B, F)}, {(B * F,)}, or {(B * F, 1)}, "
                    f"got {tuple(temporal_frame_step.shape)}"
                )
        elif temporal_frame_step.ndim == 2:
            if temporal_frame_step.shape == (B, 1):
                temporal_frame_step = repeat(
                    temporal_frame_step[:, 0], "b -> (b f)", f=F
                )
            elif temporal_frame_step.shape == (B, F):
                temporal_frame_step = rearrange(temporal_frame_step, "b f -> (b f)")
            elif temporal_frame_step.shape == (B * F, 1):
                temporal_frame_step = temporal_frame_step[:, 0]
            else:
                raise RuntimeError(
                    "Expected temporal_frame_step shape "
                    f"{(B,)}, {(B, 1)}, {(B, F)}, {(B * F,)}, or {(B * F, 1)}, "
                    f"got {tuple(temporal_frame_step.shape)}"
                )
        else:
            raise RuntimeError(
                "Expected temporal_frame_step shape "
                f"{(B,)}, {(B, 1)}, {(B, F)}, {(B * F,)}, or {(B * F, 1)}, "
                f"got {tuple(temporal_frame_step.shape)}"
            )

        temporal_frame_step = temporal_frame_step.to(dtype=c.dtype)
        return c + self.temporal_frame_step_embedder(temporal_frame_step)

    def _prepare_global_context(self, B, F, global_context, device, dtype):
        if global_context is None:
            return None
        if global_context.ndim == 4 and global_context.shape[0] == B:
            global_context = repeat(global_context, "b c h w -> b f c h w", f=F)
        elif global_context.ndim != 5 or global_context.shape[:2] != (B, F):
            raise RuntimeError(
                "Expected global_context shape "
                f"{(B, F, 3, self.global_context_size, self.global_context_size)} "
                f"or {(B, 3, self.global_context_size, self.global_context_size)}, "
                f"got {tuple(global_context.shape)}"
            )
        if global_context.shape[2] != 3:
            raise RuntimeError(
                f"Expected global_context with 3 channels, got {global_context.shape[2]}"
            )
        return global_context.to(device=device, dtype=dtype)

    def _global_context_embedding(self, B, F, c, global_context):
        if self.global_context_encoder is None or global_context is None:
            return c
        global_context = self._prepare_global_context(
            B, F, global_context, c.device, c.dtype
        )
        flat_context = rearrange(global_context, "b f c h w -> (b f) c h w")
        return c + self.global_context_encoder(flat_context)

    def _global_context_tokens(self, B, F, global_context, device, dtype):
        if self.global_context_embedder is None:
            return None

        S = self.global_context_size
        if global_context is None:
            global_context = torch.zeros(B, F, 3, S, S, device=device, dtype=dtype)
        else:
            global_context = self._prepare_global_context(
                B, F, global_context, device, dtype
            )

        flat_context = rearrange(global_context, "b f c h w -> (b f) c h w")
        context_tokens = self.global_context_embedder(flat_context)
        return (
            context_tokens + self.global_context_posemb + self.global_context_type_embed
        )

    def _object_reference_tokens(self, B, F, object_refs, device, dtype):
        if self.object_ref_embedder is None:
            return None

        R = self.object_ref_num_images
        S = self.object_ref_size
        if object_refs is None:
            object_refs = torch.zeros(B, F, R, 3, S, S, device=device, dtype=dtype)
        elif object_refs.ndim == 4 and object_refs.shape == (R, 3, S, S):
            object_refs = object_refs[None, None].expand(B, F, -1, -1, -1, -1)
        elif object_refs.ndim == 5 and object_refs.shape == (B, R, 3, S, S):
            object_refs = object_refs[:, None].expand(-1, F, -1, -1, -1, -1)
        elif object_refs.ndim == 5 and object_refs.shape == (B * F, R, 3, S, S):
            object_refs = rearrange(
                object_refs, "(b f) r c h w -> b f r c h w", b=B, f=F
            )
        elif object_refs.ndim == 6 and object_refs.shape == (B, F, R, 3, S, S):
            pass
        else:
            raise RuntimeError(
                "Expected object_refs shape "
                f"{(R, 3, S, S)}, {(B, R, 3, S, S)}, "
                f"{(B * F, R, 3, S, S)}, or {(B, F, R, 3, S, S)}, "
                f"got {tuple(object_refs.shape)}"
            )

        object_refs = object_refs.to(device=device, dtype=dtype)
        flat_refs = rearrange(object_refs, "b f r c h w -> (b f r) c h w")
        ref_tokens = self.object_ref_embedder(flat_refs)
        ref_tokens = rearrange(
            ref_tokens,
            "(bf r) p d -> bf (r p) d",
            bf=B * F,
            r=R,
        )
        return ref_tokens + self.object_ref_posemb + self.object_ref_type_embed

    def _condition_frames(
        self,
        B,
        F,
        x,
        t,
        y,
        mask_size_cond,
        mask_precision_mode,
        mask_precision_severity,
        temporal_frame_step,
        global_context,
        object_refs,
    ):
        t = t.reshape(-1)
        if t.shape[0] == B:
            t2d = repeat(t, "b -> (b f)", f=F)
        elif t.shape[0] == B * F:
            t2d = t
        else:
            raise RuntimeError(
                f"Unexpected timestep length {t.shape[0]} (expected {B} or  {B* F})."
            )
        y = y.reshape(-1)
        if y.shape[0] == B:
            y2d = repeat(y, "b -> (b f)", f=F)
        elif y.shape[0] == B * F:
            y2d = y
        else:
            raise RuntimeError(
                f"Unexpected timestep length {y.shape[0]} (expected {B} or  {B* F})."
            )

        t_emb = self.t_embedder(t2d)  # (B*F, D )
        y_emb = self.y_embedder(y2d)  # (B*F, D)
        c = t_emb + y_emb
        c = self._mask_size_embedding(B, F, c, mask_size_cond)
        c = self._mask_precision_embedding(
            B, F, c, mask_precision_mode, mask_precision_severity
        )
        c = self._temporal_frame_step_embedding(B, F, c, temporal_frame_step)
        c = self._global_context_embedding(B, F, c, global_context)
        global_context_tokens = self._global_context_tokens(
            B, F, global_context, x.device, x.dtype
        )
        object_ref_tokens = self._object_reference_tokens(
            B, F, object_refs, x.device, x.dtype
        )

        return c, y_emb, global_context_tokens, object_ref_tokens


class JiTViD(VideoConditioning):
    """
    Just video Transformer.
    - Take video (B,F,C,H,W)
    - Run JiT blocks per-frame in batch flatten (B*F)
    - After last transformer block, apply MotionModule across time on TOKEN SPACE
    - Then run final_layer + unpatchify per frame and return (B,F,C,H,W)
    - question on pos_emb + temp_emb !!!!!
    """

    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        out_channels=None,
        hidden_size=768,  # 1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        num_register_tokens=0,
        cond_embed_dim=None,
        mask_size_conditioning=False,
        mask_prediction=False,
        temporal_frame_step_conditioning=False,
        max_frames=8,
        motion_num_heads=8,
        motion_num_layers=2,
        motion_every=0,
        global_context_conditioning=False,
        global_context_mode=None,
        global_context_size=128,
        object_ref_num_images=0,
        object_ref_size=64,
    ):
        super().__init__()
        if num_register_tokens < 0:
            raise ValueError("num_register_tokens must be >= 0")
        if motion_every < 0:
            raise ValueError("motion_every must be >= 0")
        if global_context_mode in (None, ""):
            global_context_mode = "adaln" if global_context_conditioning else "none"
        self.in_channels = in_channels
        self.out_channels = in_channels if out_channels is None else out_channels
        self.out_channel = self.out_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_register_tokens = num_register_tokens
        self.num_classes = num_classes
        self.max_frames = max_frames
        self.detail = None
        self.motion_every = motion_every
        self._init_conditioning(
            hidden_size,
            num_classes,
            patch_size,
            bottleneck_dim,
            mask_size_conditioning,
            mask_prediction,
            temporal_frame_step_conditioning,
            global_context_mode,
            global_context_size,
            object_ref_num_images,
            object_ref_size,
        )

        # linear embed
        self.x_embedder = BottleneckPatchEmbed(
            input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True
        )

        # use fixed sin-cos embedding combine with x later
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, hidden_size), requires_grad=False
        )
        # self.temp_embed = nn.Parameter(torch.zeros(1, num_frames, hidden_size), requires_grad=False)

        if self.num_register_tokens > 0:
            self.register_tokens = nn.Parameter(
                torch.zeros(1, self.num_register_tokens, hidden_size)
            )
            torch.nn.init.normal_(self.register_tokens, std=0.02)

        # in-context cls token
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(
                torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True
            )
            torch.nn.init.normal_(self.in_context_posemb, std=0.02)
        self._init_context_positions(hidden_size)

        # rope
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=0,
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=(
                self.num_register_tokens
                + self.global_context_tokens_per_frame
                + self.object_ref_token_count
                + self.in_context_len
            ),
        )

        # transformer
        self.blocks = nn.ModuleList(
            [
                JiTBlock(
                    hidden_size,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                    proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                )
                for i in range(depth)
            ]
        )

        motion_module_kwargs = dict(
            in_channels=hidden_size,
            num_attention_heads=motion_num_heads,
            num_transformer_block=motion_num_layers,
            attention_block_types=("Temporal_Self", "Temporal_Self"),
            temporal_position_encoding=True,
            temporal_position_encoding_max_len=max_frames,
            temporal_attention_dim_div=1,
            zero_initialize=True,
        )
        if self.motion_every == 0:
            self.motion_insert_layers = [depth - 1]
            self.motion_module = SharedMotionModule(**motion_module_kwargs)
        else:
            self.motion_insert_layers = [
                i
                for i in range(depth)
                if ((i + 1) % self.motion_every) == 0 or i == depth - 1
            ]
            self.motion_modules = nn.ModuleList(
                [
                    SharedMotionModule(**motion_module_kwargs)
                    for _ in self.motion_insert_layers
                ]
            )

        # linear predict
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.mask_final_layer = (
            FinalLayer(hidden_size, patch_size, 1) if mask_prediction else None
        )

        self.initialize_weights()

    def _apply_motion_on_patches(self, x, B, F, Hp, Wp, motion_module, prefix_tokens):
        if prefix_tokens > 0:
            prefix = x[:, :prefix_tokens]
            patches = x[:, prefix_tokens:]
        else:
            prefix = None
            patches = x

        patches = rearrange(patches, "(b f) (h w) d -> b f d h w", b=B, f=F, h=Hp, w=Wp)
        patches = motion_module(patches)
        patches = rearrange(patches, "b f d h w -> (b f) (h w) d")

        return torch.cat([prefix, patches], dim=1) if prefix is not None else patches

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # restore identity-like start for motion module
        if hasattr(self, "motion_module"):
            self.motion_module.temporal_transformer.proj_out = zero_module(
                self.motion_module.temporal_transformer.proj_out
            )
        if hasattr(self, "motion_modules"):
            for motion_module in self.motion_modules:
                motion_module.temporal_transformer.proj_out = zero_module(
                    motion_module.temporal_transformer.proj_out
                )

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1], int(self.x_embedder.num_patches**0.5)
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))
        # temp_embed = get_1d_sincos_temp_embed(self.temp_embed.shape[-1], self.temp_embed.shape[-2])
        # self.temp_embed.data.copy_(torch.from_numpy(temp_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        if self.mask_size_embedder is not None:
            nn.init.constant_(self.mask_size_embedder[-1].weight, 0)
            nn.init.constant_(self.mask_size_embedder[-1].bias, 0)
        if self.mask_precision_mode_embedder is not None:
            nn.init.constant_(self.mask_precision_mode_embedder.weight, 0)
            nn.init.constant_(self.mask_precision_severity_embedder[-1].weight, 0)
            nn.init.constant_(self.mask_precision_severity_embedder[-1].bias, 0)
        if self.temporal_frame_step_embedder is not None:
            nn.init.constant_(self.temporal_frame_step_embedder.mlp[-1].weight, 0)
            nn.init.constant_(self.temporal_frame_step_embedder.mlp[-1].bias, 0)
        if self.global_context_encoder is not None:
            nn.init.constant_(self.global_context_encoder.proj[-1].weight, 0)
            nn.init.constant_(self.global_context_encoder.proj[-1].bias, 0)
        if self.global_context_embedder is not None:
            w1 = self.global_context_embedder.proj1.weight.data
            nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
            w2 = self.global_context_embedder.proj2.weight.data
            nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
            nn.init.constant_(self.global_context_embedder.proj2.bias, 0)
        if self.object_ref_embedder is not None:
            w1 = self.object_ref_embedder.proj1.weight.data
            nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
            w2 = self.object_ref_embedder.proj2.weight.data
            nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
            nn.init.constant_(self.object_ref_embedder.proj2.bias, 0)

        # Zero-out adaLN modulation layers:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        if self.mask_final_layer is not None:
            nn.init.constant_(self.mask_final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.mask_final_layer.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(self.mask_final_layer.linear.weight, 0)
            nn.init.constant_(self.mask_final_layer.linear.bias, 0)

    def unpatchify(self, x, p, B=None, F=None, channels=None):
        """
        x: (B*F, T, p*p*C)
        return: (B, F, C, H, W)   if B and F are given
                (B*F, C, H, W)    otherwise
        """
        c = self.out_channels if channels is None else channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(x.shape[0], c, h * p, w * p)  # (B*F, C, H, W)

        if B is not None and F is not None:
            imgs = rearrange(imgs, "(b f) c h w -> b f c h w", b=B, f=F)

        return imgs

    # ---------------------------
    #  forward video
    # ---------------------------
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
        """
        x: (B, F, C, H, W) tensor of video inputs
        t: (B,)  tensor of diffusion timesteps
        y: (B,)  tensor of class labels
        """

        assert x.dim() == 5, f"expected video input (B,F,C,H,W), got {x.shape}"
        B, F, C, H, W = x.shape
        assert F <= self.max_frames, f"frames={F} > max_frames={self.max_frames}"
        Hp = H // self.patch_size
        Wp = W // self.patch_size

        x = rearrange(x, "b f c h w -> (b f) c h w")
        frames = x
        x = self.x_embedder(frames) + self.pos_embed

        c, y_emb, global_context_tokens, object_ref_tokens = self._condition_frames(
            B,
            F,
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

        if self.detail is not None:
            residual, fine = self.detail.encode(frames, c)
            x = x + residual

        inserted_registers = False
        inserted_global_context = False
        inserted_object_refs = False
        inserted_in_context = False
        motion_idx = 0
        for i, block in enumerate(self.blocks):
            if i == self.in_context_start:
                prefix_tokens = []
                if self.num_register_tokens > 0:
                    prefix_tokens.append(
                        self.register_tokens.expand(x.shape[0], -1, -1)
                    )
                    inserted_registers = True
                if global_context_tokens is not None:
                    prefix_tokens.append(global_context_tokens)
                    inserted_global_context = True
                if object_ref_tokens is not None:
                    prefix_tokens.append(object_ref_tokens)
                    inserted_object_refs = True
                if self.in_context_len > 0:
                    in_context_tokens = y_emb.unsqueeze(1).repeat(
                        1, self.in_context_len, 1
                    )
                    in_context_tokens += self.in_context_posemb
                    prefix_tokens.append(in_context_tokens)
                    inserted_in_context = True
                if prefix_tokens:
                    x = torch.cat(prefix_tokens + [x], dim=1)
            x = block(
                x,
                c,
                (
                    self.feat_rope
                    if i < self.in_context_start
                    else self.feat_rope_incontext
                ),
            )
            if self.motion_every > 0 and i in self.motion_insert_layers:
                prefix_tokens = self.num_register_tokens if inserted_registers else 0
                if inserted_global_context:
                    prefix_tokens += self.global_context_tokens_per_frame
                if inserted_object_refs:
                    prefix_tokens += self.object_ref_token_count
                if inserted_in_context:
                    prefix_tokens += self.in_context_len
                x = self._apply_motion_on_patches(
                    x, B, F, Hp, Wp, self.motion_modules[motion_idx], prefix_tokens
                )
                motion_idx += 1

        prefix_tokens = self.num_register_tokens if inserted_registers else 0
        if inserted_global_context:
            prefix_tokens += self.global_context_tokens_per_frame
        if inserted_object_refs:
            prefix_tokens += self.object_ref_token_count
        if inserted_in_context:
            prefix_tokens += self.in_context_len
        x = x[:, prefix_tokens:]

        if self.motion_every == 0:
            x = self._apply_motion_on_patches(
                x, B, F, Hp, Wp, self.motion_module, prefix_tokens=0
            )

        features = x
        x = self.final_layer(features, c)
        output = self.unpatchify(x, self.patch_size, B=B, F=F)

        if self.detail is not None:
            correction = self.detail.decode(features, fine, c)
            output = output + self.unpatchify(
                correction, self.detail.patch_size, B=B, F=F
            )

        if self.mask_final_layer is not None:
            mask_logits = self.mask_final_layer(features, c)
            mask_logits = self.unpatchify(
                mask_logits, self.patch_size, B=B, F=F, channels=1
            )
            return output, mask_logits

        return output


JiTVid_VARIANT_CONFIGS = {
    "JiTVid-B/8": dict(
        depth=12,
        hidden_size=768,
        num_heads=12,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=4,
        patch_size=8,
    ),
    "JiTVid-B/16": dict(
        depth=12,
        hidden_size=768,
        num_heads=12,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=4,
        patch_size=16,
    ),
    "JiTVid-B/32": dict(
        depth=12,
        hidden_size=768,
        num_heads=12,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=4,
        patch_size=32,
    ),
    "JiTVid-L/16": dict(
        depth=24,
        hidden_size=1024,
        num_heads=16,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        patch_size=16,
    ),
    "JiTVid-L/32": dict(
        depth=24,
        hidden_size=1024,
        num_heads=16,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        patch_size=32,
    ),
    "JiTVid-H/16": dict(
        depth=32,
        hidden_size=1280,
        num_heads=16,
        bottleneck_dim=256,
        in_context_len=32,
        in_context_start=10,
        patch_size=16,
    ),
    "JiTVid-H/32": dict(
        depth=32,
        hidden_size=1280,
        num_heads=16,
        bottleneck_dim=256,
        in_context_len=32,
        in_context_start=10,
        patch_size=32,
    ),
}
