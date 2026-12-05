"""The Qwen4-35B-A3B language model: embedding, 40 hyper-connection
decoder layers (30 GatedDeltaNet + 10 QSA attention), final stream mixer,
quantized lm_head. No final norm exists in this architecture (the mixer
output feeds the head directly) — verified against the checkpoint's
tensor inventory.

Cache layout (per request):
  cache = {"offset": int, "layers": [layer_cache, ...]}
  linear layer_cache: {"conv", "rec", + PLE: "ple_conv", "ple_tokens"}
  attention layer_cache: {"k", "v", "index_keys", "index_pos", "offset"}
All state updates rebind entries to fresh arrays (MLX arrays are
immutable), so snapshot/restore is a shallow copy — this is what the
speculative verify loop and the server's prefix snapshots build on.
"""

from __future__ import annotations

from typing import Dict, Optional, Set

import mlx.core as mx
import mlx.nn as nn

from .attention import Attention, Rotary
from .config import TextConfig
from .gated_delta import gated_delta_update
from .hyper import GatedResidual, inject
from .moe import SparseMoeBlock
from .norms import RMSNormGated
from .ple import PLELayer
from .weights import QEmbedding, QLinear, qlinear


class GatedDeltaNet:
    def __init__(self, cfg: TextConfig, tree: dict, prefix: str):
        self.num_v_heads = cfg.linear_num_value_heads
        self.num_k_heads = cfg.linear_num_key_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel = cfg.linear_conv_kernel_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.in_proj_qkv = qlinear(tree, prefix + ".in_proj_qkv")
        self.in_proj_z = qlinear(tree, prefix + ".in_proj_z")
        self.in_proj_b = qlinear(tree, prefix + ".in_proj_b")
        self.in_proj_a = qlinear(tree, prefix + ".in_proj_a")
        self.conv_weight = tree[prefix + ".conv1d.weight"]  # (conv_dim, K, 1)
        self.A_log = tree[prefix + ".A_log"]
        self.dt_bias = tree[prefix + ".dt_bias"]
        self.norm = RMSNormGated(
            tree[prefix + ".norm.weight"],
            eps=cfg.rms_norm_eps,
            activation=cfg.output_gate_type or cfg.hidden_act,
        )
        self.out_proj = qlinear(tree, prefix + ".out_proj")

    def _conv(self, conv_input: mx.array) -> mx.array:
        """Depthwise causal conv (kernel 4, dilation 1) + silu.

        Decode (single step) uses the reference's fp32 accumulate path;
        longer inputs use the plain form over slices.
        """
        w = self.conv_weight[:, :, 0]  # (conv_dim, K)
        if conv_input.shape[1] == self.conv_kernel:
            weight = w.T.astype(mx.float32)  # (K, conv_dim)
            out = mx.sum(conv_input.astype(mx.float32) * weight[None], axis=1)
            return nn.silu(out.astype(conv_input.dtype))[:, None, :]
        L = conv_input.shape[1] - (self.conv_kernel - 1)
        out = mx.zeros(
            (conv_input.shape[0], L, conv_input.shape[2]), dtype=conv_input.dtype
        )
        for j in range(self.conv_kernel):
            seg = conv_input[:, j : j + L]
            out = out + seg * w[:, j].astype(conv_input.dtype)[None, None]
        return nn.silu(out)

    def __call__(self, x: mx.array, cache: dict) -> mx.array:
        B, S, _ = x.shape
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)
        z = z.reshape(B, S, -1, self.head_v_dim)

        conv_state = cache.get("conv")
        if conv_state is None:
            conv_state = mx.zeros(
                (B, self.conv_kernel - 1, self.conv_dim), dtype=x.dtype
            )
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        cache["conv"] = conv_input[:, -(self.conv_kernel - 1) :]
        conv_out = self._conv(conv_input)

        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        # Qwen4 normalization: L2 (eps inside the sum), q scaled by 1/sqrt(d).
        scale = q.shape[-1] ** -0.5
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6) * scale
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)

        if cache.get("record"):
            # Speculative verify round: run sequentially and snapshot the
            # recurrent state after every token so trim_cache can roll
            # back to the accepted prefix.
            states: list = []
            cache["_conv_input"] = conv_input
            out, state = gated_delta_update(
                q, k, v, a, b, self.A_log, self.dt_bias,
                state=cache.get("rec"), force_sequential=True, collect=states,
            )
            cache["_rec_states"] = states
        else:
            out, state = gated_delta_update(
                q, k, v, a, b, self.A_log, self.dt_bias, state=cache.get("rec")
            )
        cache["rec"] = state
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))


class DecoderLayer:
    def __init__(self, cfg: TextConfig, rotary: Rotary, tree: dict, idx: int):
        prefix = f"model.layers.{idx}"
        self.is_linear = cfg.is_linear(idx)
        if self.is_linear:
            self.branch_attn = GatedDeltaNet(cfg, tree, prefix + ".linear_attn")
        else:
            self.branch_attn = Attention(cfg, rotary, tree, prefix + ".self_attn")
        self.mlp = SparseMoeBlock(cfg, tree, prefix + ".mlp")
        self.attn_hyper = GatedResidual(cfg, tree, prefix + ".attn_hyper_connection")
        self.mlp_hyper = GatedResidual(cfg, tree, prefix + ".mlp_hyper_connection")
        self.ple: Optional[PLELayer] = None
        if idx + 1 in cfg.ple_layer_ids:
            self.ple = PLELayer(cfg, tree, prefix + ".ple")

    def __call__(self, hidden, input_ids, cache, position_ids):
        if self.ple is not None:
            hidden = hidden + self.ple(hidden, input_ids, cache)
        mixed, hyper_input, iw = self.attn_hyper(hidden)
        if self.is_linear:
            branch = self.branch_attn(mixed, cache)
        else:
            branch = self.branch_attn(mixed, cache, position_ids)
        hidden = inject(branch, hyper_input, iw)
        mixed, hyper_input, iw = self.mlp_hyper(hidden)
        branch = self.mlp(mixed)
        return inject(branch, hyper_input, iw)


class Qwen4Model:
    def __init__(self, cfg: TextConfig, tree: dict):
        self.cfg = cfg
        self.rotary = Rotary(cfg.rotary_dim, cfg.rope_theta)
        self.embed_tokens = QEmbedding(
            tree["model.embed_tokens.weight"], tree["model.embed_tokens.scales"]
        )
        self.layers = [
            DecoderLayer(cfg, self.rotary, tree, i) for i in range(cfg.num_hidden_layers)
        ]
        self.final_mixer = GatedResidual(
            cfg, tree, "model.hyper_connection_mixer", use_combine=False
        )
        self.lm_head = QLinear(tree["lm_head.weight"], tree["lm_head.scales"])
        self.hc_count = cfg.hc_count

    def new_cache(self) -> dict:
        layers = []
        for i, layer in enumerate(self.layers):
            if layer.is_linear:
                entry = {"conv": None, "rec": None}
                if layer.ple is not None:
                    entry["ple_conv"] = None
                    entry["ple_tokens"] = None
            else:
                entry = {"k": None, "v": None, "index_keys": None, "index_pos": None, "offset": 0}
            layers.append(entry)
        return {"offset": 0, "layers": layers}

    @staticmethod
    def snapshot(cache: dict) -> dict:
        return {
            "offset": cache["offset"],
            "layers": [dict(entry) for entry in cache["layers"]],
        }

    @staticmethod
    def restore(cache: dict, snap: dict) -> None:
        cache["offset"] = snap["offset"]
        cache["layers"] = [dict(entry) for entry in snap["layers"]]

    def trim_cache(self, cache: dict, offset_before: int, keep_total: int) -> None:
        """Roll a verify round's cache back to `keep_total` tokens.

        The round fed tokens starting at offset_before and advanced every
        layer to cache["offset"]; only the first
        (keep_total - offset_before) of those tokens are committed.
        Requires the round to have run with record=True on linear layers.
        """
        keep_block = keep_total - offset_before
        assert keep_block >= 1, "a verify round always commits the anchor"
        for layer, entry in zip(self.layers, cache["layers"]):
            if layer.is_linear:
                conv_input = entry.pop("_conv_input")
                states = entry.pop("_rec_states")
                entry["rec"] = states[keep_block - 1]
                entry["conv"] = conv_input[:, keep_block : keep_block + 3]
                if layer.ple is not None:
                    history = entry.pop("_ple_history")
                    ple_conv_input = entry.pop("_ple_conv_input")
                    entry["ple_tokens"] = history[:, keep_block : keep_block + 2]
                    entry["ple_conv"] = ple_conv_input[:, keep_block : keep_block + 9]
            else:
                if entry["k"] is not None:
                    entry["k"] = entry["k"][:, :, :keep_total]
                    entry["v"] = entry["v"][:, :, :keep_total]
                if entry["index_keys"] is not None:
                    entry["index_keys"] = entry["index_keys"][:, :keep_total]
                    entry["index_pos"] = entry["index_pos"][:keep_total]
                entry["offset"] = keep_total
        cache["offset"] = keep_total

    def forward(
        self,
        input_ids: mx.array,
        cache: dict,
        capture_layers: Optional[Set[int]] = None,
        capture_pre_mixer: bool = False,
    ):
        """Run tokens through the trunk.

        Returns (mixed_hidden [B, L, hidden], taps) where taps maps layer
        index -> post-mixer hidden at that layer (for DFlash2), plus
        taps["pre_mixer"] -> the raw 4-stream state before the final mixer
        (for MTP) when requested.
        """
        B, L = input_ids.shape
        offset = cache["offset"]
        position_ids = mx.arange(offset, offset + L, dtype=mx.int32)
        h = self.embed_tokens(input_ids).astype(mx.bfloat16)
        h = mx.tile(h, (1, 1, self.hc_count))
        taps: Dict = {}
        capture_layers = capture_layers or set()
        for i, layer in enumerate(self.layers):
            h = layer(h, input_ids, cache["layers"][i], position_ids)
            if i in capture_layers:
                taps[i] = self.final_mixer(h)
        cache["offset"] = offset + L
        if capture_pre_mixer:
            taps["pre_mixer"] = h
        return self.final_mixer(h), taps

    def logits(self, hidden: mx.array) -> mx.array:
        return self.lm_head(hidden)

    def __call__(self, input_ids: mx.array, cache: dict, **kwargs):
        hidden, taps = self.forward(input_ids, cache, **kwargs)
        return self.logits(hidden), taps
