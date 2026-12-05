"""Sparse MoE block: router + SwitchGLU routed experts + shared expert.

Routing math follows the reference exactly: softmax (precise) over the
router logits, top-k by argpartition, scores renormalized when
norm_topk_prob, routed output = sum_k score_k * expert_k(x).
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from .config import TextConfig
from .weights import DenseLinear, QLinear, QSwitchLinear, dense_linear, qlinear


def swiglu(gate: mx.array, up: mx.array) -> mx.array:
    # Reference uses the fp32 "precise" form: silu in fp32, product in fp32.
    out = nn.silu(gate.astype(mx.float32)) * up.astype(mx.float32)
    return out.astype(gate.dtype)


class SwitchGLU:
    def __init__(self, tree: dict, prefix: str):
        self.gate_proj = QSwitchLinear(
            tree[prefix + ".gate_proj.weight"], tree[prefix + ".gate_proj.scales"]
        )
        self.up_proj = QSwitchLinear(
            tree[prefix + ".up_proj.weight"], tree[prefix + ".up_proj.scales"]
        )
        self.down_proj = QSwitchLinear(
            tree[prefix + ".down_proj.weight"], tree[prefix + ".down_proj.scales"]
        )

    @classmethod
    def from_parts(cls, gate_proj, up_proj, down_proj) -> "SwitchGLU":
        obj = cls.__new__(cls)
        obj.gate_proj = gate_proj
        obj.up_proj = up_proj
        obj.down_proj = down_proj
        return obj

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: (B, L, D); indices: (B, L, k). gather_qmm wants x as (..., 1, D)
        # broadcast against the k selected experts per token.
        x = mx.expand_dims(x, (-2, -3))  # (B, L, 1, 1, D)
        gate = self.gate_proj(x, indices)
        up = self.up_proj(x, indices)
        out = self.down_proj(swiglu(gate, up), indices)
        return out.squeeze(-2)  # (B, L, k, D)


class MLP:
    """Dense SwiGLU MLP (shared expert, MTP layer)."""

    def __init__(self, gate: QLinear, up: QLinear, down: QLinear):
        self.gate_proj = gate
        self.up_proj = up
        self.down_proj = down

    @classmethod
    def from_parts(cls, gate, up, down) -> "MLP":
        obj = cls.__new__(cls)
        obj.gate_proj = gate
        obj.up_proj = up
        obj.down_proj = down
        return obj

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class SparseMoeBlock:
    def __init__(self, cfg: TextConfig, tree: dict, prefix: str):
        self.num_experts = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.norm_topk_prob = cfg.norm_topk_prob
        self.gate = dense_linear(tree, prefix + ".gate")
        self.switch_mlp = SwitchGLU(tree, prefix + ".switch_mlp")
        self.shared_expert = MLP(
            qlinear(tree, prefix + ".shared_expert.gate_proj"),
            qlinear(tree, prefix + ".shared_expert.up_proj"),
            qlinear(tree, prefix + ".shared_expert.down_proj"),
        )
        self.shared_expert_gate = dense_linear(tree, prefix + ".shared_expert_gate")

    @classmethod
    def from_parts(cls, gate, switch_mlp, shared_expert, shared_expert_gate,
                   top_k: int, norm_topk_prob: bool) -> "SparseMoeBlock":
        obj = cls.__new__(cls)
        obj.num_experts = None
        obj.top_k = top_k
        obj.norm_topk_prob = norm_topk_prob
        obj.gate = gate
        obj.switch_mlp = switch_mlp
        obj.shared_expert = shared_expert
        obj.shared_expert_gate = shared_expert_gate
        return obj

    def __call__(self, x: mx.array) -> mx.array:
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k :]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = self.switch_mlp(x, inds)
        y = (y * scores[..., None]).sum(axis=-2)
        shared = self.shared_expert(x) * mx.sigmoid(self.shared_expert_gate(x))
        return y + shared
