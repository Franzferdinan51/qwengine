"""Gated-residual (hyper-connection) mixer.

The transformer's residual stream is hc_count=4 parallel streams of
hidden_size, carried as one (…, 4*hidden) tensor. Each block: normalize the
streams, mix them down to one branch input through a low-rank projection,
run the branch, then inject the branch output back into the streams with
per-stream gates.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from .config import TextConfig
from .norms import Qwen4RMSNorm
from .weights import QLinear


class GatedResidual:
    def __init__(self, cfg: TextConfig, tree: dict, prefix: str, use_combine: bool = True):
        self.hc_count = cfg.hc_count
        self.hidden_size = cfg.hidden_size
        hc_hidden = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4RMSNorm(
            tree[prefix + ".hc_norm.weight"], group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.down = QLinear(
            tree[prefix + ".input_mix_weight_down.weight"],
            tree[prefix + ".input_mix_weight_down.scales"],
        )
        self.up = QLinear(
            tree[prefix + ".input_mix_weight_up.weight"],
            tree[prefix + ".input_mix_weight_up.scales"],
        )
        self.use_combine = use_combine
        self.inject_proj: Optional[QLinear] = None
        if use_combine:
            self.inject_proj = QLinear(
                tree[prefix + ".block_inject_weight.weight"],
                tree[prefix + ".block_inject_weight.scales"],
            )

    @classmethod
    def from_parts(cls, hc_norm, down, up, inject_proj, hc_count: int,
                   hidden_size: int) -> "GatedResidual":
        """Build with prebuilt (e.g. dense BF16) linears — the MTP head."""
        obj = cls.__new__(cls)
        obj.hc_count = hc_count
        obj.hidden_size = hidden_size
        obj.hc_norm = hc_norm
        obj.down = down
        obj.up = up
        obj.use_combine = inject_proj is not None
        obj.inject_proj = inject_proj
        return obj

    def __call__(self, hyper_input: mx.array):
        normed = self.hc_norm(hyper_input)
        mix = nn.silu(self.down(normed) / self.hc_count)
        projected = self.up(mix)
        streams = normed.reshape(*normed.shape[:-1], self.hc_count, self.hidden_size)
        weights = mx.sigmoid(projected).reshape(
            *projected.shape[:-1], self.hc_count, self.hidden_size
        )
        mixed = mx.mean(weights * streams, axis=-2)
        if not self.use_combine:
            return mixed
        injection = self.inject_proj(normed)
        injection_weights = 2 * mx.sigmoid(injection / self.hc_count)
        return mixed, hyper_input, injection_weights


def inject(branch: mx.array, hyper_input: mx.array, injection_weights: mx.array) -> mx.array:
    """Add a branch output into the 4 streams with per-stream weights."""
    inj = branch[..., None, :] * injection_weights[..., None]
    return hyper_input + inj.reshape(*hyper_input.shape)
