"""Full-attention (QSA) layers: rotary, the lightning indexer that picks
key blocks, and the attention block itself.

V1 uses the indexer's boolean-mask path with dense SDPA over the cache —
numerically the reference's selection semantics, without the gathered-block
kernel (that is a P6 hardening item). The engine is single-request, so there
is no left padding anywhere; the reference's padded paths are not ported.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Optional

import mlx.core as mx

from .config import TextConfig
from .norms import Qwen4RMSNorm
from .weights import QLinear


class Rotary:
    """Partial RoPE. For text positions MRoPE collapses to plain RoPE:
    every axis carries the same position, so the section layout is moot.
    Half-split pairing, exactly as the reference's interleaved apply."""

    def __init__(self, rotary_dim: int, base: float):
        self.rotary_dim = rotary_dim
        inv_freq = base ** (
            -mx.arange(0, rotary_dim, 2, dtype=mx.float32) / rotary_dim
        )
        self.inv_freq = inv_freq  # (rotary_dim/2,)

    def __call__(self, x: mx.array, positions: mx.array) -> mx.array:
        # x: (B, H, L, D); positions: (L,) int
        angles = positions.astype(mx.float32)[:, None] * self.inv_freq[None, :]
        emb = mx.concatenate([angles, angles], axis=-1)  # (L, rotary_dim)
        cos = mx.cos(emb)[None, None].astype(x.dtype)
        sin = mx.sin(emb)[None, None].astype(x.dtype)
        rd = self.rotary_dim
        x_rot, x_pass = x[..., :rd], x[..., rd:]
        half = rd // 2
        rotated = mx.concatenate([-x_rot[..., half:], x_rot[..., :half]], axis=-1)
        out = x_rot * cos + rotated * sin
        return mx.concatenate([out, x_pass], axis=-1) if x_pass.shape[-1] else out


class QSAIndexer:
    """Scores compressed (mean-pooled, ratio-4) key blocks and keeps the
    top `budget` tokens' worth per query, per the reference implementation."""

    def __init__(self, cfg: TextConfig, rotary: Rotary, tree: dict, prefix: str, proj=None):
        self.n_heads = cfg.indexer_n_heads
        self.head_dim = cfg.indexer_head_dim
        self.compress_ratio = cfg.indexer_compress_ratio
        self.block_topk = cfg.indexer_budget // cfg.indexer_compress_ratio
        self.rotary = rotary
        if proj is not None:
            self.index_qk_proj = proj
        else:
            self.index_qk_proj = QLinear(
                tree[prefix + ".index_qk_proj.weight"],
                tree[prefix + ".index_qk_proj.scales"],
            )
        self.q_layernorm = Qwen4RMSNorm(tree[prefix + ".q_layernorm.weight"], eps=cfg.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(tree[prefix + ".k_layernorm.weight"], eps=cfg.rms_norm_eps)

    def select(self, hidden: mx.array, cache: dict, position_ids: mx.array):
        """Update the indexer cache; return a selection or None (dense)."""
        batch, seq_len, _ = hidden.shape
        past_len = cache["offset"]
        qk = self.index_qk_proj(hidden)
        qk = qk.reshape(batch, seq_len, self.n_heads + 1, self.head_dim)
        query = qk[:, :, : self.n_heads]
        raw_keys = qk[:, :, self.n_heads]  # (B, L, head_dim)

        if cache["index_keys"] is not None:
            cache["index_keys"] = mx.concatenate([cache["index_keys"], raw_keys], axis=1)
            cache["index_pos"] = mx.concatenate([cache["index_pos"], position_ids], axis=0)
        else:
            cache["index_keys"] = raw_keys
            cache["index_pos"] = position_ids
        all_keys = cache["index_keys"]
        all_pos = cache["index_pos"]

        key_len = all_keys.shape[1]
        max_complete_blocks = key_len // self.compress_ratio
        if seq_len == 1 and max_complete_blocks <= self.block_topk:
            return None

        query = self.q_layernorm(query).transpose(0, 2, 1, 3)  # (B, H, L, D)
        query = self.rotary(query, position_ids)

        pooled = all_keys[:, : max_complete_blocks * self.compress_ratio].reshape(
            batch, max_complete_blocks, self.compress_ratio, self.head_dim
        )
        pooled = mx.mean(pooled.astype(mx.float32), axis=2).astype(all_keys.dtype)
        pooled = self.k_layernorm(pooled)  # (B, nblocks, D)
        block_positions = all_pos[mx.arange(max_complete_blocks) * self.compress_ratio]
        pooled = self.rotary(pooled[:, None], block_positions)  # (B, 1, nblocks, D)

        scores = query.astype(mx.float32) @ pooled.astype(mx.float32).transpose(0, 1, 3, 2)
        scores = mx.sum(mx.maximum(scores, 0), axis=1)  # (B, L, nblocks)
        scores = scores / math.sqrt(self.head_dim)

        query_ends = past_len + mx.arange(seq_len, dtype=mx.int32) + 1  # (L,)
        complete_counts = query_ends // self.compress_ratio  # (L,)
        block_ids = mx.arange(max_complete_blocks, dtype=mx.int32)
        valid = block_ids[None, None] < complete_counts[None, :, None]
        scores = mx.where(valid, scores, -mx.inf)
        if max_complete_blocks < self.block_topk:
            scores = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, self.block_topk - max_complete_blocks)],
                constant_values=-mx.inf,
            )
        selected = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ].astype(mx.int32)
        selected = mx.where(
            selected < complete_counts[None, :, None], selected, -1
        )
        return SimpleNamespace(
            selected_blocks=selected,  # (B, L, block_topk)
            query_ends=query_ends,  # (L,)
            complete_counts=complete_counts,  # (L,)
            key_len=key_len,
        )

    def build_mask(self, sel) -> mx.array:
        batch = sel.selected_blocks.shape[0]
        seq_len = sel.selected_blocks.shape[1]
        key_len = sel.key_len
        ratio = self.compress_ratio
        token_idx_pre = sel.selected_blocks[..., None] * ratio + mx.arange(
            ratio, dtype=mx.int32
        )[None, None, None]
        valid_pre = (sel.selected_blocks[..., None] >= 0) & (token_idx_pre < key_len)
        token_idx = token_idx_pre.reshape(batch, seq_len, -1)
        valid_tokens = valid_pre.reshape(batch, seq_len, -1)
        token_idx = mx.where(valid_tokens, token_idx, key_len)
        selected_tokens = mx.put_along_axis(
            mx.zeros((batch, seq_len, key_len + 1), dtype=mx.bool_),
            token_idx,
            valid_tokens,
            axis=-1,
        )[..., :key_len]
        tokens = mx.arange(key_len)
        tail = (tokens[None, None] >= (sel.complete_counts * ratio)[None, :, None]) & (
            tokens[None, None] < sel.query_ends[None, :, None]
        )
        causal = tokens[None, None] < sel.query_ends[None, :, None]
        use_sparse = sel.complete_counts > self.block_topk  # (L,)
        mask = mx.where(use_sparse[None, :, None], selected_tokens | tail, causal)
        return mask[:, None]  # (B, 1, L, S)


class Attention:
    """Qwen Sparse Attention block (gated output, per-head q/k norms)."""

    def __init__(self, cfg: TextConfig, rotary: Rotary, tree: dict, prefix: str):
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim**-0.5
        self.rotary = rotary
        self.q_proj = QLinear(tree[prefix + ".q_proj.weight"], tree[prefix + ".q_proj.scales"])
        self.k_proj = QLinear(tree[prefix + ".k_proj.weight"], tree[prefix + ".k_proj.scales"])
        self.v_proj = QLinear(tree[prefix + ".v_proj.weight"], tree[prefix + ".v_proj.scales"])
        self.o_proj = QLinear(tree[prefix + ".o_proj.weight"], tree[prefix + ".o_proj.scales"])
        self.q_norm = Qwen4RMSNorm(tree[prefix + ".q_norm.weight"], eps=cfg.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(tree[prefix + ".k_norm.weight"], eps=cfg.rms_norm_eps)
        self.indexer = QSAIndexer(cfg, rotary, tree, prefix + ".indexer")

    @classmethod
    def from_parts(cls, cfg: TextConfig, rotary: Rotary, tree: dict, prefix: str,
                   q_proj, k_proj, v_proj, o_proj, index_proj) -> "Attention":
        """Build with prebuilt (e.g. dense BF16) linears — the MTP head."""
        obj = cls.__new__(cls)
        obj.n_heads = cfg.num_attention_heads
        obj.n_kv_heads = cfg.num_key_value_heads
        obj.head_dim = cfg.head_dim
        obj.scale = cfg.head_dim**-0.5
        obj.rotary = rotary
        obj.q_proj, obj.k_proj, obj.v_proj, obj.o_proj = q_proj, k_proj, v_proj, o_proj
        obj.q_norm = Qwen4RMSNorm(tree[prefix + ".q_norm.weight"], eps=cfg.rms_norm_eps)
        obj.k_norm = Qwen4RMSNorm(tree[prefix + ".k_norm.weight"], eps=cfg.rms_norm_eps)
        obj.indexer = QSAIndexer(cfg, rotary, tree, prefix + ".indexer", proj=index_proj)
        return obj

    def __call__(self, x: mx.array, cache: dict, position_ids: mx.array) -> mx.array:
        B, L, _ = x.shape
        selection = self.indexer.select(x, cache, position_ids)

        q_out = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)
        queries, gate = mx.split(
            q_out.reshape(B, L, self.n_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        queries = self.rotary(queries, position_ids)
        keys = self.rotary(keys, position_ids)

        if cache["k"] is not None:
            cache["k"] = mx.concatenate([cache["k"], keys], axis=2)
            cache["v"] = mx.concatenate([cache["v"], values], axis=2)
        else:
            cache["k"], cache["v"] = keys, values
        keys, values = cache["k"], cache["v"]
        cache["offset"] += L

        if selection is None:
            mask = "causal" if L > 1 else None
            out = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=self.scale, mask=mask
            )
        else:
            mask = self.indexer.build_mask(selection)
            out = mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=self.scale, mask=mask
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out * mx.sigmoid(gate))
