"""Self-checks for the hand-written attention / 2D RoPE in models/transformer.py.

Run (no pytest needed):
    uv run python tests/test_transformer.py
"""

import sys
import traceback
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dl_project.models.transformer import (
    EncoderLayer,
    RoPE2D,
    SelfAttention,
    TinyTransformer,
)

torch.manual_seed(0)
HEAD_DIM, H, W = 32, 24, 32  # C5 grid of a 1024 x 768 input


def test_rope_freqs():
    """每一軸 head_dim / 4 組通道對，第 0 組角速度為 1。"""
    r = RoPE2D(HEAD_DIM)
    assert r.freqs.shape == (HEAD_DIM // 4,), r.freqs.shape
    assert torch.isclose(r.freqs[0], torch.tensor(1.0))
    cos, sin = r.angles(H, W, "cpu")
    assert cos.shape == sin.shape == (H * W, HEAD_DIM // 2), cos.shape


def test_rotate_keeps_norm():
    """旋轉不改變每個向量的長度。"""
    r = RoPE2D(HEAD_DIM)
    cos, sin = r.angles(H, W, "cpu")
    t = torch.randn(2, 4, H * W, HEAD_DIM)
    out = r.rotate(t, cos, sin)
    assert out.shape == t.shape
    assert torch.allclose(out.norm(dim=-1), t.norm(dim=-1), atol=1e-5)


def test_rope_origin_is_identity():
    """位置 (0, 0) 的 token 不旋轉。"""
    r = RoPE2D(HEAD_DIM)
    cos, sin = r.angles(H, W, "cpu")
    t = torch.randn(1, 1, H * W, HEAD_DIM)
    assert torch.allclose(r.rotate(t, cos, sin)[..., 0, :], t[..., 0, :], atol=1e-6)


def test_rope_is_relative():
    """q.k 只取決於相對位移：兩個 token 一起平移，內積不變。"""
    r = RoPE2D(HEAD_DIM)
    cos, sin = r.angles(H, W, "cpu")
    q, k = torch.randn(HEAD_DIM), torch.randn(HEAD_DIM)

    def dot(pq, pk):  # pq, pk = (x, y)
        t = torch.zeros(1, 1, H * W, HEAD_DIM)
        iq, ik = pq[1] * W + pq[0], pk[1] * W + pk[0]  # row-major token index
        t[0, 0, iq], t[0, 0, ik] = q, k
        rt = r.rotate(t, cos, sin)[0, 0]
        return (rt[iq] * rt[ik]).sum()

    a = dot((3, 5), (10, 2))
    b = dot((3 + 7, 5 + 4), (10 + 7, 2 + 4))  # same offset, shifted
    c = dot((3, 5), (11, 2))  # different offset
    assert torch.isclose(a, b, atol=1e-4), (a, b)
    assert not torch.isclose(a, c, atol=1e-4), "x 位移改變時內積應該要變"
    d = dot((3, 5), (10, 3))  # y offset changes
    assert not torch.isclose(a, d, atol=1e-4), "y 位移改變時內積應該要變"


def test_attention_matches_pytorch():
    """rope=None 時和 nn.MultiheadAttention 完全一樣（同一組權重）。"""
    ref = nn.MultiheadAttention(256, 8, batch_first=True).eval()
    mine = SelfAttention(256, 8).eval()
    mine.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 50, 256)
    with torch.no_grad():
        want = ref(x, x, x, need_weights=False)[0]
        got = mine(x, (5, 10))
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()


def test_encoder_layer_matches_pytorch():
    """rope=None 時和 nn.TransformerEncoderLayer(norm_first, gelu) 完全一樣。"""
    ref = nn.TransformerEncoderLayer(
        256, 8, 1024, 0.1, activation="gelu", batch_first=True, norm_first=True
    ).eval()
    mine = EncoderLayer(256, 8, 4, 0.1).eval()
    mine.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(2, 50, 256)
    with torch.no_grad():
        assert torch.allclose(mine(x, (5, 10)), ref(x), atol=1e-5)


def test_tiny_transformer_rope_trains():
    """pos="rope" 輸出形狀正確、梯度有限，dropout 只在 train 模式作用。"""
    m = TinyTransformer(pos="rope")
    x = torch.randn(2, 2048, H, W, requires_grad=True)
    y = m(x)
    assert y.shape == (2, 256, H, W), y.shape
    y.square().mean().backward()
    assert all(
        torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None
    )
    m.eval()
    with torch.no_grad():
        assert torch.equal(m(x), m(x)), "eval 模式下輸出應該固定"


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001  (report every failure)
            failed += 1
            where = traceback.extract_tb(e.__traceback__)[-1]
            msg = str(e).splitlines()[0] if str(e) else ""
            print(
                f"FAIL  {name}: {type(e).__name__}: {msg}  ({Path(where.filename).name}:{where.lineno})"
            )
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
