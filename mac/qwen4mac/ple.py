"""PLE (per-layer embedding) / ngram engram injection.

Present on exactly one layer (index 1). The 160M-row ngram table is part of
the model and is NEVER stripped: rows are gathered from the MXFP4 shards
and dequantized per lookup, exactly as the checkpoint stores them.

Hash math ported from the reference: token n-grams (n=2,3) are mixed with
per-layer splitmix64-derived odd multipliers, reduced modulo per-head prime
vocab sizes, and offset into one flat table. Shifts never cross an EOS
boundary (segments restart at EOS).
"""

from __future__ import annotations

import math
from typing import List, Optional

import mlx.core as mx
import mlx.nn as nn

from .config import TextConfig
from .norms import Qwen4RMSNorm
from .weights import QEmbedding, QLinear


class NGramEmbedding:
    def __init__(self, cfg: TextConfig, tree: dict, prefix: str):
        self.ngram_size = cfg.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = cfg.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.eos_token_id = cfg.eos_token_id
        self.layer_multipliers = tree[prefix + ".layer_multipliers"]  # (ngram_size,) int64
        self.head_vocab_sizes = tree[prefix + ".ngram_heads_vocab_sizes"]
        self.head_offsets = tree[prefix + ".ngram_heads_offsets"]
        self.shards: List[QEmbedding] = []
        self.shard_offsets: List[int] = []
        offset = 0
        for i in range(cfg.split_ngram_parts):
            w = tree[f"{prefix}.ngram_embedding.shards.{i}.weight"]
            s = tree[f"{prefix}.ngram_embedding.shards.{i}.scales"]
            self.shards.append(QEmbedding(w, s))
            self.shard_offsets.append(offset)
            offset += w.shape[0]
        self.total_rows = offset
        self.row_width = self.shards[0].weight.shape[1] * 8  # packed uint32 -> values

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int) -> mx.array:
        if shift == 0:
            return token_ids
        batch, seq_len = token_ids.shape
        positions = mx.arange(seq_len, dtype=mx.int64)
        eos_positions = mx.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = mx.cummax(eos_positions, axis=1)
        previous_eos = mx.concatenate(
            [mx.full((batch, 1), -1, dtype=mx.int64), previous_eos_inclusive[:, :-1]],
            axis=1,
        )
        segment_start = previous_eos + 1
        position_in_segment = positions[None] - segment_start
        source_positions = positions - shift
        gather_positions = mx.broadcast_to(
            mx.maximum(source_positions, 0)[None], (batch, seq_len)
        )
        shifted = mx.take_along_axis(token_ids, gather_positions, axis=1)
        valid = (position_in_segment >= shift) & (source_positions[None] >= 0)
        return mx.where(valid, shifted, self.eos_token_id)

    def _gather(self, indices: mx.array) -> mx.array:
        """Gather rows from the sharded table. indices: int64 (...,) -> (..., row_width)."""
        import bisect

        flat = indices.reshape(-1)
        mx.eval(flat)
        host = [int(v) for v in flat.tolist()]
        by_shard: dict[int, list[int]] = {}
        for pos, row in enumerate(host):
            shard = bisect.bisect_right(self.shard_offsets, row) - 1
            by_shard.setdefault(shard, []).append(pos)
        result = mx.zeros((len(host), self.row_width), dtype=mx.bfloat16)
        for shard, positions in by_shard.items():
            local = mx.array(
                [host[p] - self.shard_offsets[shard] for p in positions], dtype=mx.int32
            )
            values = self.shards[shard](local).astype(mx.bfloat16)
            result = result.at[mx.array(positions, dtype=mx.int32)].add(values)
        return result.reshape(*indices.shape, self.row_width)

    def __call__(self, input_ids: mx.array, cache: dict) -> mx.array:
        input_ids = input_ids.astype(mx.int64)
        batch = input_ids.shape[0]
        if cache.get("ple_tokens") is not None:
            previous = cache["ple_tokens"]
        else:
            previous = mx.full(
                (batch, self.context_len), self.eos_token_id, dtype=mx.int64
            )
        history = mx.concatenate([previous, input_ids], axis=-1)
        cache["ple_tokens"] = history[:, -self.context_len :]
        if cache.get("record"):
            cache["_ple_history"] = history

        shifted = [
            self._shift_right_ignore_eos(history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed = mx.bitwise_xor(
                    mixed, shifted[position] * self.layer_multipliers[position]
                )
            sizes = self.head_vocab_sizes[start:end]
            offsets = self.head_offsets[start:end]
            ids = mixed[..., None] % sizes[None, None] + offsets[None, None]
            blocks.append(ids)
        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -input_ids.shape[1] :]
        embeddings = self._gather(ngram_ids)
        return embeddings.reshape(*embeddings.shape[:-2], -1)


class PLELayer:
    def __init__(self, cfg: TextConfig, tree: dict, prefix: str):
        self.hidden_size = cfg.hidden_size
        self.hc_count = cfg.hc_count
        hc_hidden = self.hidden_size * self.hc_count
        self.ple_embedding = NGramEmbedding(cfg, tree, prefix + ".ple_embedding")
        self.key_proj = QLinear(
            tree[prefix + ".key_proj.weight"], tree[prefix + ".key_proj.scales"]
        )
        self.value_proj = QLinear(
            tree[prefix + ".value_proj.weight"], tree[prefix + ".value_proj.scales"]
        )
        self.norm_key = Qwen4RMSNorm(
            tree[prefix + ".norm_key.weight"], group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.norm_query = Qwen4RMSNorm(
            tree[prefix + ".norm_query.weight"], group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.norm_conv = Qwen4RMSNorm(
            tree[prefix + ".norm_conv.weight"], group_size=self.hidden_size, eps=cfg.rms_norm_eps
        )
        self.conv_weight = tree[prefix + ".conv1d.weight"]  # (hc_hidden, K, 1)
        self.dilation = cfg.ngram_size
        self.state_len = (cfg.ple_conv_kernel_size - 1) * self.dilation

    def _short_conv(self, x: mx.array, cache: dict) -> mx.array:
        batch = x.shape[0]
        if cache.get("ple_conv") is not None:
            state = cache["ple_conv"]
        else:
            state = mx.zeros((batch, self.state_len, x.shape[-1]), dtype=x.dtype)
        conv_input = mx.concatenate([state, x], axis=1)
        cache["ple_conv"] = conv_input[:, -self.state_len :]
        if cache.get("record"):
            cache["_ple_conv_input"] = conv_input
        # Depthwise dilated conv, kernel K=4, dilation=3: out[t] = sum_j w[j] * in[t + j*3]
        w = self.conv_weight[:, :, 0]  # (channels, K)
        L = x.shape[1]
        out = mx.zeros_like(x)
        for j in range(w.shape[1]):
            seg = conv_input[:, j * self.dilation : j * self.dilation + L]
            out = out + seg * w[:, j].astype(x.dtype)[None, None]
        return nn.silu(out)

    def __call__(self, hidden_states: mx.array, input_ids: mx.array, cache: dict) -> mx.array:
        embeddings = self.ple_embedding(input_ids, cache)
        keys = self.norm_key(self.key_proj(embeddings)).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        values = self.value_proj(embeddings)
        queries = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(self.hidden_size)
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated = mx.sigmoid(gate) * values[..., None, :]
        gated = gated.reshape(*hidden_states.shape)
        normed = self.norm_conv(gated)
        return gated + self._short_conv(normed, cache)
