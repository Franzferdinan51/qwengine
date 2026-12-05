"""Qwen4 normalization layers.

Qwen4's RMSNorm weights are zero-centered: the effective scale is
``1 + weight`` (this is the single easiest numerics trap in the arch).
The gated variant used inside GatedDeltaNet is a standard RMSNorm whose
output is multiplied by an activation of a gate projection.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class Qwen4RMSNorm:
    """RMSNorm with (1 + weight) scaling, fp32 internals, optional grouping."""

    def __init__(self, weight: mx.array, group_size: int | None = None, eps: float = 1e-6):
        self.weight = weight
        self.group_size = group_size
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        dtype = x.dtype
        y = x.astype(mx.float32)
        w = self.weight.astype(mx.float32)
        if self.group_size is not None:
            y = y.reshape(*y.shape[:-1], -1, self.group_size)
            w = w.reshape(-1, self.group_size)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + self.eps)
        y = y * (1.0 + w)
        return y.reshape(x.shape).astype(dtype)


class RMSNormGated:
    """Standard RMSNorm, then multiply by sigmoid/silu of a gate."""

    def __init__(self, weight: mx.array, eps: float = 1e-6, activation: str = "sigmoid"):
        self.weight = weight
        self.eps = eps
        self.activation = activation

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        dtype = x.dtype
        y = mx.fast.rms_norm(x, self.weight, self.eps).astype(mx.float32)
        gate = gate.astype(mx.float32)
        if self.activation == "sigmoid":
            gate = mx.sigmoid(gate)
        else:
            gate = nn.silu(gate)
        return (y * gate).astype(dtype)
