"""DFlash2 drafter (pristine RadixArk checkpoint) + speculative driver.

The drafter is a 5-layer sliding-window Qwen3-style model with grouped
dynamic causal convolutions around its attention and MLP, and a
candidate-selector lattice head. It has no embedding or lm_head of its
own: both are bound from the target model. Ported from mlx-vlm 0.8.3's
drafters (qwen3_dflash base + dflash2), batch=1 (this engine serves one
request at a time).

DFlash2 is greedy-only upstream (the selector's path distribution is
not a per-position distribution), so the driver runs temperature 0.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from .attention import Rotary
from .generate import Engine
from .model import Qwen4Model
from .moe import swiglu
from .speculation import Mode, SpeculationController
from .verify import verify_round_greedy


def _rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


class _Linear:
    def __init__(self, weight: mx.array):
        self.weight = weight

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.T


class _GroupedDynamicCausalConv:
    def __init__(self, tree: dict, prefix: str, group_size: int):
        self.base_kernel = tree[prefix + ".base_kernel"]  # (2, K, hidden)
        self.kernel_projection = _Linear(tree[prefix + ".kernel_projection.weight"])
        self.kernel_size = self.base_kernel.shape[1]
        self.group_size = group_size

    def _convolve(self, hidden: mx.array, dynamic: mx.array, base: mx.array) -> mx.array:
        batch, length, hidden_size = hidden.shape
        groups = hidden_size // self.group_size
        blocks = hidden.reshape(batch, length, groups, self.group_size)
        dynamic = dynamic.reshape(batch, length, base.shape[0], groups, 1)
        output = mx.zeros_like(blocks)
        for offset in range(base.shape[0]):
            if offset == 0:
                values = blocks
            else:
                values = mx.concatenate(
                    [mx.zeros_like(blocks[:, :offset]), blocks[:, :-offset]], axis=1
                )
            kernel = base[offset].reshape(1, 1, groups, self.group_size).astype(hidden.dtype)
            output = output + (kernel + dynamic[:, :, offset]) * values
        return output.reshape(hidden.shape)

    def prepare(self, hidden: mx.array):
        groups = hidden.shape[-1] // self.group_size
        dynamic = self.kernel_projection(hidden).reshape(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        prepared = self._convolve(hidden, dynamic[..., 0, :, :], self.base_kernel[0])
        return prepared, dynamic[..., 1, :, :]

    def finish(self, hidden: mx.array, dynamic: mx.array) -> mx.array:
        return self._convolve(hidden, dynamic, self.base_kernel[1])


class _DFlashAttention:
    def __init__(self, cfg: "DFlashConfig", tree: dict, prefix: str, rotary: Rotary):
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.sliding_window = cfg.sliding_window
        self.is_causal = cfg.is_causal
        self.rotary = rotary
        self.q_proj = _Linear(tree[prefix + ".q_proj.weight"])
        self.k_proj = _Linear(tree[prefix + ".k_proj.weight"])
        self.v_proj = _Linear(tree[prefix + ".v_proj.weight"])
        self.o_proj = _Linear(tree[prefix + ".o_proj.weight"])
        self.q_norm_w = tree[prefix + ".q_norm.weight"]
        self.k_norm_w = tree[prefix + ".k_norm.weight"]
        self.eps = cfg.rms_norm_eps

    def __call__(self, x: mx.array, x_ctx: mx.array, cache: dict) -> mx.array:
        B, L, _ = x.shape
        S = x_ctx.shape[1]
        keep_ctx = self.sliding_window - 1
        if S > keep_ctx:
            skip = S - keep_ctx
            x_ctx = x_ctx[:, skip:]
            S = x_ctx.shape[1]
            cache["offset"] += skip

        queries = self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)
        queries = _rms_norm(queries, self.q_norm_w, self.eps).transpose(0, 2, 1, 3)
        ctx_keys = self.k_proj(x_ctx).reshape(B, S, self.n_kv_heads, self.head_dim)
        ctx_keys = _rms_norm(ctx_keys, self.k_norm_w, self.eps).transpose(0, 2, 1, 3)
        ctx_values = self.v_proj(x_ctx).reshape(B, S, self.n_kv_heads, self.head_dim)
        ctx_values = ctx_values.transpose(0, 2, 1, 3)
        prop_keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        prop_keys = _rms_norm(prop_keys, self.k_norm_w, self.eps).transpose(0, 2, 1, 3)
        prop_values = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)
        prop_values = prop_values.transpose(0, 2, 1, 3)

        base_offset = cache["offset"]
        queries = self.rotary(queries, mx.arange(base_offset + S, base_offset + S + L))
        ctx_keys = self.rotary(ctx_keys, mx.arange(base_offset, base_offset + S))
        prop_keys = self.rotary(prop_keys, mx.arange(base_offset + S, base_offset + S + L))

        if cache["k"] is not None:
            keys = mx.concatenate([cache["k"], ctx_keys], axis=2)
            values = mx.concatenate([cache["v"], ctx_values], axis=2)
        else:
            keys, values = ctx_keys, ctx_values
        if keys.shape[2] > keep_ctx:
            keys = keys[:, :, -keep_ctx:]
            values = values[:, :, -keep_ctx:]
        cache["k"], cache["v"] = keys, values
        cache["offset"] += S
        ctx_len = keys.shape[2]

        keys = mx.concatenate([keys, prop_keys], axis=2)
        values = mx.concatenate([values, prop_values], axis=2)
        query_pos = ctx_len + mx.arange(L)[:, None]
        key_pos = mx.arange(ctx_len + L)[None]
        context = (key_pos < ctx_len) & (query_pos - key_pos < self.sliding_window)
        block = key_pos >= ctx_len
        if self.is_causal:
            block = block & (key_pos <= query_pos)
        mask = (context | block)[None, None]
        out = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class _MLP:
    def __init__(self, tree: dict, prefix: str):
        self.gate_proj = _Linear(tree[prefix + ".gate_proj.weight"])
        self.up_proj = _Linear(tree[prefix + ".up_proj.weight"])
        self.down_proj = _Linear(tree[prefix + ".down_proj.weight"])

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class _DFlash2Layer:
    def __init__(self, cfg: "DFlashConfig", tree: dict, idx: int, rotary: Rotary):
        prefix = f"layers.{idx}"
        self.self_attn = _DFlashAttention(cfg, tree, prefix + ".self_attn", rotary)
        self.mlp = _MLP(tree, prefix + ".mlp")
        self.input_layernorm_w = tree[prefix + ".input_layernorm.weight"]
        self.post_attention_layernorm_w = tree[prefix + ".post_attention_layernorm.weight"]
        self.attention_conv = _GroupedDynamicCausalConv(
            tree, prefix + ".attention_conv", cfg.conv_group_size
        )
        self.mlp_conv = _GroupedDynamicCausalConv(
            tree, prefix + ".mlp_conv", cfg.conv_group_size
        )
        self.eps = cfg.rms_norm_eps

    def __call__(self, x: mx.array, x_ctx: mx.array, cache: dict) -> mx.array:
        residual = x
        h, kernel = self.attention_conv.prepare(
            _rms_norm(x, self.input_layernorm_w, self.eps)
        )
        x = residual + self.attention_conv.finish(self.self_attn(h, x_ctx, cache), kernel)
        residual = x
        h, kernel = self.mlp_conv.prepare(
            _rms_norm(x, self.post_attention_layernorm_w, self.eps)
        )
        return residual + self.mlp_conv.finish(self.mlp(h), kernel)


class _CandidateSelector:
    def __init__(self, cfg: "DFlashConfig", tree: dict):
        self.top_k = cfg.selector_top_k
        self.predecessor_codebook = tree["candidate_selector.predecessor_codebook.weight"]
        self.successor_codebook = tree["candidate_selector.successor_codebook.weight"]
        self.hidden_projection = _Linear(
            tree["candidate_selector.hidden_projection.weight"]
        )

    def select(self, hidden: mx.array, logits: mx.array, anchor_ids: mx.array) -> mx.array:
        candidates = mx.argpartition(logits, -self.top_k, axis=-1)[..., -self.top_k :]
        unary = mx.take_along_axis(logits, candidates, axis=-1)
        hidden = self.hidden_projection(hidden)
        predecessor = anchor_ids.reshape(-1)
        path = []
        for position in range(hidden.shape[1]):
            edges = mx.sum(
                self.predecessor_codebook[predecessor][:, None]
                * hidden[:, position, None]
                * self.successor_codebook[candidates[:, position]],
                axis=-1,
            )
            selected = mx.argmax(unary[:, position] + edges, axis=-1).reshape(-1)
            predecessor = mx.take_along_axis(
                candidates[:, position], selected[:, None], axis=-1
            )[:, 0]
            path.append(predecessor)
        return mx.stack(path, axis=1)


@dataclass
class DFlashConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    sliding_window: int
    rms_norm_eps: float
    is_causal: bool
    block_size: int
    target_layer_ids: List[int]
    mask_token_id: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    output_multiplier: float = 1.0
    final_logit_softcapping: Optional[float] = None
    input_embedding_scale: float = 1.0
    rope_theta: float = 10000000.0

    @classmethod
    def load(cls, folder: Path) -> "DFlashConfig":
        raw = json.loads((folder / "config.json").read_text())
        dflash = raw.get("dflash_config", {})
        return cls(
            hidden_size=raw["hidden_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw["head_dim"],
            sliding_window=raw["sliding_window"],
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            is_causal=bool(raw.get("is_causal", True)),
            block_size=dflash.get("block_size", raw.get("block_size", 8)),
            target_layer_ids=dflash["target_layer_ids"],
            mask_token_id=dflash["mask_token_id"],
            conv_kernel_size=dflash["conv_kernel_size"],
            conv_group_size=dflash["conv_group_size"],
            selector_rank=dflash["selector_rank"],
            selector_top_k=dflash["selector_top_k"],
            output_multiplier=dflash.get("output_multiplier", 1.0),
            final_logit_softcapping=dflash.get("final_logit_softcapping"),
            input_embedding_scale=dflash.get("input_embedding_scale", 1.0),
            rope_theta=raw.get("rope_theta", 10000000.0),
        )


class DFlash2Drafter:
    """Bound to a Qwen4Model: shares its embedding and lm_head."""

    def __init__(self, folder: str | Path, target: Qwen4Model):
        folder = Path(folder)
        self.cfg = DFlashConfig.load(folder)
        weights: Dict[str, mx.array] = {}
        for shard in sorted(folder.glob("*.safetensors")):
            weights.update(mx.load(str(shard)))
        tree: Dict[str, mx.array] = {}
        for key, value in weights.items():
            key = key.removeprefix("model.")
            if key in (
                "candidate_selector.predecessor_codebook",
                "candidate_selector.successor_codebook",
            ):
                key = key + ".weight"
            tree[key] = value
        self.target = target
        self.rotary = Rotary(self.cfg.head_dim, self.cfg.rope_theta)
        self.fc = _Linear(tree["fc.weight"])
        self.hidden_norm_w = tree["hidden_norm.weight"]
        self.norm_w = tree["norm.weight"]
        self.layers = [
            _DFlash2Layer(self.cfg, tree, i, self.rotary)
            for i in range(self.cfg.num_hidden_layers)
        ]
        self.selector = _CandidateSelector(self.cfg, tree)
        self.eps = self.cfg.rms_norm_eps

    def new_cache(self) -> List[dict]:
        return [{"k": None, "v": None, "offset": 0} for _ in self.layers]

    def _hidden(self, inputs: mx.array, target_hidden: mx.array, caches: List[dict]) -> mx.array:
        h = self.target.embed_tokens(inputs) * self.cfg.input_embedding_scale
        h_ctx = _rms_norm(self.fc(target_hidden), self.hidden_norm_w, self.eps)
        for layer, cache in zip(self.layers, caches):
            h = layer(h, h_ctx, cache)
        return _rms_norm(h, self.norm_w, self.eps)

    def _logits(self, hidden: mx.array) -> mx.array:
        logits = self.target.logits(hidden) * self.cfg.output_multiplier
        if self.cfg.final_logit_softcapping is not None:
            softcap = self.cfg.final_logit_softcapping
            logits = mx.tanh(logits / softcap) * softcap
        return logits

    def draft_block(
        self, anchor: int, target_hidden: mx.array, caches: List[dict], block_size: int
    ) -> List[int]:
        """Propose block_size - 1 draft tokens after `anchor`.

        target_hidden: concatenated target taps (…, S, 5*hidden) for the
        context tokens committed since the last call.
        """
        if block_size <= 1:
            return []
        block = mx.array(
            [[anchor] + [self.cfg.mask_token_id] * (block_size - 1)], dtype=mx.int32
        )
        draft_hidden = self._hidden(block, target_hidden, caches)[:, 1:]
        drafts = self.selector.select(
            draft_hidden, self._logits(draft_hidden), mx.array([anchor], dtype=mx.int32)
        )
        mx.eval(drafts)
        return [int(t) for t in drafts[0].tolist()]


@dataclass
class SpecStats:
    rounds: int = 0
    offered: int = 0
    accepted: int = 0
    tokens: int = 0
    seconds: float = 0.0

    @property
    def tokens_per_round(self) -> float:
        return self.tokens / self.rounds if self.rounds else 0.0


class DFlashGenerator:
    """Greedy speculative generation: DFlash2 drafts + target verify."""

    def __init__(self, engine: Engine, drafter: DFlash2Drafter, block_size: int = 8):
        self.engine = engine
        self.drafter = drafter
        self.block_size = block_size
        self.tap_ids = set(drafter.cfg.target_layer_ids)
        self.controller = SpeculationController(
            mode=Mode.DFLASH, max_mtp=block_size - 1
        )

    def _concat_taps(self, taps: dict) -> mx.array:
        return mx.concatenate(
            [taps[i] for i in self.drafter.cfg.target_layer_ids], axis=-1
        )

    def _prefill(self, cache: dict, prompt_ids: List[int]):
        logits = None
        tap_chunks = []
        for start in range(0, len(prompt_ids), 512):
            part = prompt_ids[start : start + 512]
            hidden, taps = self.engine.model.forward(
                mx.array([part], dtype=mx.int32), cache, capture_layers=self.tap_ids
            )
            logits = self.engine.model.logits(hidden[:, -1])
            tap_chunks.append(self._concat_taps(taps))
            mx.eval(logits)
        return logits, mx.concatenate(tap_chunks, axis=1)

    def generate(
        self,
        prompt_ids: List[int],
        max_tokens: int = 256,
        eos_ids: Optional[List[int]] = None,
        on_token=None,
    ) -> tuple[List[int], SpecStats]:
        eos_ids = eos_ids if eos_ids is not None else [self.engine.cfg.eos_token_id]
        model = self.engine.model
        cache = self.engine.new_cache()
        dcaches = self.drafter.new_cache()
        stats = SpecStats()
        t_start = time.perf_counter()

        logits, ctx_hidden = self._prefill(cache, prompt_ids)
        anchor = int(mx.argmax(logits[0]).item())
        generated = [anchor]
        if on_token is not None:
            on_token(anchor)
        if anchor in eos_ids or max_tokens <= 1:
            stats.tokens = len(generated)
            stats.seconds = time.perf_counter() - t_start
            return generated, stats

        drafts = self.drafter.draft_block(anchor, ctx_hidden, dcaches, self.block_size)
        while len(generated) < max_tokens:
            t0 = time.perf_counter()
            committed, accepted, _logits, taps = verify_round_greedy(
                model, cache, anchor, drafts, capture_layers=self.tap_ids
            )
            dt = time.perf_counter() - t0
            self.controller.record_step(1 + len(drafts), dt, 0.0)
            self.controller.record_mtp_outcome(len(drafts), accepted)
            stats.rounds += 1
            stats.offered += len(drafts)
            stats.accepted += accepted
            # Committed taps = block positions [anchor] + accepted drafts.
            ctx_hidden = self._concat_taps(
                {i: t[:, : 1 + accepted] for i, t in taps.items()}
            )
            stop = False
            for tok in committed:
                generated.append(tok)
                if on_token is not None:
                    on_token(tok)
                if tok in eos_ids or len(generated) >= max_tokens:
                    stop = True
                    break
            if stop:
                break
            anchor = committed[-1]
            drafts = self.drafter.draft_block(
                anchor, ctx_hidden, dcaches, self.block_size
            )
        stats.tokens = len(generated)
        stats.seconds = time.perf_counter() - t_start
        return generated, stats
