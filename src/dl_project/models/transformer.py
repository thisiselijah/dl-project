"""
Transformer blocks shared by the ResTrans* models.

    sine_pos_2d     fixed 2D sine-cosine positional encoding (DETR style), added to tokens
    RoPE2D          axial 2D rotary position embedding, rotates q and k inside attention
    SelfAttention   multi-head self-attention, optionally with RoPE2D
    EncoderLayer    pre-norm self-attention + GELU MLP
    TinyTransformer global self-attention over the C5 feature map
                    pos="sine": PyTorch nn.TransformerEncoder + additive sine encoding
                    pos="rope": the hand-written Encoder below with 2D RoPE

SelfAttention / EncoderLayer use nn.MultiheadAttention / nn.TransformerEncoderLayer's
parameter names and give identical outputs without RoPE (tests/test_transformer.py:
`uv run python tests/test_transformer.py`).
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def sine_pos_2d(h, w, dim, device=None):
    """Fixed 2D sine-cosine positional encoding -> (h * w, dim).

    Half of the channels encode y, the other half encode x (as in DETR).
    """
    assert dim % 4 == 0, "dim must be divisible by 4"
    half = dim // 2
    freqs = torch.exp(
        torch.arange(0, half, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / half)
    )  # (half/2,)

    def encode(n):
        pos = torch.arange(n, device=device, dtype=torch.float32)[:, None] * freqs
        return torch.cat([pos.sin(), pos.cos()], dim=1)  # (n, half)

    ey = encode(h)[:, None, :].expand(h, w, half)
    ex = encode(w)[None, :, :].expand(h, w, half)
    return torch.cat([ey, ex], dim=-1).reshape(h * w, dim)


class RoPE2D(nn.Module):
    """Axial 2D RoPE for one attention head of size head_dim (divisible by 4).

    前一半通道依 token 的 x 旋轉，後一半依 y 旋轉；
    每一軸有 n_pairs 組 (2i, 2i+1) 通道對，第 j 組的角速度是 theta ** (-j / n_pairs)。
    """

    def __init__(self, head_dim, theta=100.0):
        super().__init__()
        assert head_dim % 4 == 0, "head_dim must be divisible by 4"
        n_pairs = head_dim // 4  # 一軸佔 head_dim / 2 個通道，兩兩一對
        freqs = theta ** (-torch.arange(n_pairs, dtype=torch.float32) / n_pairs)
        self.register_buffer("freqs", freqs, persistent=False)

    def angles(self, h, w, device):
        """-> cos, sin, 各 (h * w, head_dim / 2), float32；token 依 row-major 排列。"""
        ys, xs = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        f = self.freqs.to(device)
        # 角度 = 位置 x 角速度：(h*w, 1) * (n_pairs,) -> (h*w, n_pairs)，先 x 再 y
        ang = torch.cat([xs.reshape(-1, 1) * f, ys.reshape(-1, 1) * f], dim=1)
        return ang.cos(), ang.sin()

    @staticmethod
    def rotate(t, cos, sin):
        """t (B, heads, N, head_dim) -> 同形狀；把 (2i, 2i+1) 這對通道轉 angle_i。

        提示：用 fp32 算，最後 .to(t.dtype) 轉回去。
        """
        t1, t2 = t.float()[..., 0::2], t.float()[..., 1::2]
        # 2x2 旋轉矩陣：[cos -sin; sin cos] @ [t1; t2]
        out = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
        return out.flatten(-2).to(t.dtype)


class SelfAttention(nn.Module):
    """Multi-head self-attention; rope=None 時就是一般的 attention。

    參數名稱沿用 nn.MultiheadAttention（in_proj_weight / in_proj_bias / out_proj），
    這樣之後可以載入舊 checkpoint 來驗證。
    """

    def __init__(self, dim, heads, dropout=0.0, rope=None):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.dropout = dropout
        self.rope = rope
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        self.out_proj = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)
        nn.init.zeros_(
            self.out_proj.bias
        )  # nn.MultiheadAttention 也把 out_proj.bias 設 0

    def forward(self, x, hw):
        """x (B, N, C), hw = (h, w) of the token grid -> (B, N, C)"""
        B, N, C = x.shape
        d = C // self.heads
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)  # (B, N, 3C)
        # 3C 的排列是 [q | k | v]，每段內再分 heads 個 d -> view 時「3」在「heads」前面
        # (B, N, 3, heads, d) 的維度編號 0..4 -> 目標 (3, B, heads, N, d)
        q, k, v = qkv.view(B, N, 3, self.heads, d).permute(2, 0, 3, 1, 4)
        if self.rope is not None:  # 只轉 q, k；v 是被加權平均的內容，不帶位置
            cos, sin = self.rope.angles(*hw, x.device)
            q = self.rope.rotate(q, cos, sin)
            k = self.rope.rotate(k, cos, sin)
        p = self.dropout if self.training else 0.0  # dropout 只在訓練時作用
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)  # (B, heads, N, d)
        out = out.transpose(1, 2).reshape(B, N, C)  # heads 和 N 對調後再合併
        return self.out_proj(out)


class EncoderLayer(nn.Module):
    """Pre-norm：x = x + drop(attn(norm1(x)))；x = x + drop(linear2(drop(gelu(linear1(norm2(x))))))

    要和 nn.TransformerEncoderLayer(norm_first=True, activation="gelu", batch_first=True)
    算出一樣的結果；子模組名稱用 self_attn / linear1 / linear2 / norm1 / norm2。
    """

    def __init__(self, dim, heads, mlp_ratio=4, dropout=0.1, rope=None):
        super().__init__()
        self.self_attn = SelfAttention(dim, heads, dropout, rope)
        self.linear1 = nn.Linear(dim, dim * mlp_ratio)
        self.linear2 = nn.Linear(dim * mlp_ratio, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)  # 沒有參數，名稱不影響 state_dict

    def forward(self, x, hw):
        # 殘差 1：attention（先 norm 再 attention = pre-norm）
        x = x + self.drop(self.self_attn(self.norm1(x), hw))
        # 殘差 2：MLP，dim -> 4*dim -> GELU -> dim
        y = self.linear2(self.drop(F.gelu(self.linear1(self.norm2(x)))))
        return x + self.drop(y)


class Encoder(nn.Module):
    """EncoderLayer 疊 depth 層，最後再一個 LayerNorm（名稱 layers / norm，同 nn.TransformerEncoder）。"""

    def __init__(self, dim, depth, heads, mlp_ratio, dropout, rope):
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderLayer(dim, heads, mlp_ratio, dropout, rope) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, hw):
        for layer in self.layers:
            x = layer(x, hw)
        return self.norm(x)


class TinyTransformer(nn.Module):
    """Global context on the C5 feature map: (B, in_ch, h, w) -> (B, dim, h, w).

    pos = "sine": 絕對位置編碼加在 token 上，PyTorch 內建 encoder（原本的模型）
    pos = "rope": 手刻 Encoder，每層 attention 裡用 2D RoPE，token 不加位置編碼
    """

    def __init__(
        self,
        in_ch=2048,
        dim=256,
        depth=3,
        heads=8,
        mlp_ratio=4,
        dropout=0.1,
        pos="sine",
    ):
        super().__init__()
        assert pos in ("sine", "rope"), pos
        self.pos = pos
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=1)
        if pos == "sine":
            layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=dim * mlp_ratio,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                layer,
                num_layers=depth,
                norm=nn.LayerNorm(dim),
                enable_nested_tensor=False,
            )
        else:
            rope = RoPE2D(dim // heads)
            self.encoder = Encoder(dim, depth, heads, mlp_ratio, dropout, rope)
        self.dim = dim

    def forward(self, x):
        x = self.proj(x)  # (B, dim, h, w)
        B, C, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, h*w, dim)
        if self.pos == "sine":
            tokens = tokens + sine_pos_2d(h, w, C, device=x.device).to(tokens.dtype)
            tokens = self.encoder(tokens)
        else:
            tokens = self.encoder(tokens, (h, w))
        return tokens.transpose(1, 2).reshape(B, C, h, w)
