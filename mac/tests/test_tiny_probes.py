"""Tiny-tensor MLX probes (run on the Mac, no model load).

Settles the two operator-semantics questions the engine's MoE and head
code depend on:
  1. mx.gather_qmm with x expanded (..., 1, 1, in) + rhs_indices (..., k)
     must equal per-expert dequantize + matmul, with output (..., k, 1, out)
     so SwitchGLU's squeeze(-2) yields (..., k, out)... (checked by shape
     + values against a manual reference).
  2. mx.quantized_matmul (transpose=True) on MXFP4 equals dequantize+matmul.

    ~/.unsloth/studio/unsloth_studio/bin/python tests/test_tiny_probes.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx


def manual_switch(x, w, s, indices, group_size=32):
    """x: (B, L, D); indices: (B, L, k) -> (B, L, k, out) by hand."""
    B, L, D = x.shape
    k = indices.shape[-1]
    outs = []
    for i in range(k):
        wi = mx.dequantize(
            w[indices[:, :, i]], s[indices[:, :, i]],
            group_size=group_size, bits=4, mode="mxfp4",
        )  # (B, L, O, D)
        outs.append(
            (x[:, :, None].astype(mx.float32) @ wi.astype(mx.float32).transpose(0, 1, 3, 2))[:, :, 0]
        )
    return mx.stack(outs, axis=2)


def main():
    mx.random.seed(7)
    E, D, O, k = 6, 64, 48, 3
    B, L = 2, 5
    w_full = mx.random.normal((E, O, D)).astype(mx.bfloat16)
    w, s = mx.quantize(w_full, group_size=32, bits=4, mode="mxfp4")
    x = mx.random.normal((B, L, D)).astype(mx.bfloat16)
    indices = mx.random.randint(0, E, (B, L, k))

    got = mx.gather_qmm(
        mx.expand_dims(x, (-2, -3)), w, s, None,
        rhs_indices=indices, transpose=True,
        group_size=32, bits=4, mode="mxfp4", sorted_indices=False,
    )
    mx.eval(got)
    print("gather_qmm output shape:", got.shape)
    ref = manual_switch(x, w, s, indices)
    got_squeezed = got.squeeze(-2) if got.shape[-2] == 1 else got
    if got_squeezed.shape != ref.shape:
        print(f"SHAPE MISMATCH: gather {got.shape} vs manual {ref.shape}")
        return 1
    err = float(mx.max(mx.abs(got_squeezed.astype(mx.float32) - ref)).item())
    print(f"gather_qmm max abs err vs manual: {err:.4f}")
    assert err < 0.6, "gather_qmm deviates from manual dequantized matmul"

    wl, sl = mx.quantize(mx.random.normal((O, D)).astype(mx.bfloat16),
                         group_size=32, bits=4, mode="mxfp4")
    y = mx.quantized_matmul(x, wl, scales=sl, biases=None, transpose=True,
                            group_size=32, bits=4, mode="mxfp4")
    wd = mx.dequantize(wl, sl, group_size=32, bits=4, mode="mxfp4")
    y_ref = x.astype(mx.float32) @ wd.astype(mx.float32).T
    mx.eval(y)
    err2 = float(mx.max(mx.abs(y.astype(mx.float32) - y_ref)).item())
    print(f"quantized_matmul max abs err vs manual: {err2:.4f}")
    assert err2 < 0.6
    print("TINY PROBES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
