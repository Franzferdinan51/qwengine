"""Checkpoint configuration for Qwen4-35B-A3B (text stack).

Values are read from the checkpoint's config.json (the nested
text_config of the multimodal config); defaults match the verified
P0 inventory of Duckets/Qwen4-35B-A3B-MLX-mxfp4.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class TextConfig:
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    vocab_size: int = 248320
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    # layer kinds: "linear_attention" (GatedDeltaNet) or "full_attention" (QSA)
    layer_types: List[str] = field(default_factory=list)
    # linear attention
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    # MoE
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True
    # hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 256
    # PLE / engram (never stripped)
    ple_layer_ids: List[int] = field(default_factory=lambda: [2])  # 1-based
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    split_ngram_parts: int = 128
    # QSA lightning indexer
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_budget: int = 2048  # tokens
    indexer_compress_ratio: int = 4
    # misc
    hidden_act: str = "silu"
    output_gate_type: Optional[str] = "sigmoid"
    eos_token_id: int = 248044
    rope_theta: float = 10000000.0
    partial_rotary_factor: float = 0.25

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def is_linear(self, idx: int) -> bool:
        if self.layer_types:
            return self.layer_types[idx] == "linear_attention"
        # fallback pattern: 3 linear : 1 full
        return (idx + 1) % 4 != 0


def _first(d: dict, *keys, default=None):
    for key in keys:
        if key in d and d[key] is not None:
            return d[key]
    return default


def load_text_config(model_path: str | Path) -> TextConfig:
    raw = json.loads((Path(model_path) / "config.json").read_text())
    text = raw.get("text_config", raw)
    cfg = TextConfig()

    def take(name, *keys, src=None):
        value = _first(src if src is not None else text, *keys)
        if value is not None:
            setattr(cfg, name, value)

    take("hidden_size", "hidden_size")
    take("num_hidden_layers", "num_hidden_layers")
    take("num_attention_heads", "num_attention_heads")
    take("num_key_value_heads", "num_key_value_heads")
    take("head_dim", "head_dim")
    take("vocab_size", "vocab_size")
    take("max_position_embeddings", "max_position_embeddings")
    take("rms_norm_eps", "rms_norm_eps")
    take("linear_num_key_heads", "linear_num_key_heads")
    take("linear_num_value_heads", "linear_num_value_heads")
    take("linear_key_head_dim", "linear_key_head_dim")
    take("linear_value_head_dim", "linear_value_head_dim")
    take("linear_conv_kernel_dim", "linear_conv_kernel_dim")
    take("num_experts", "num_experts")
    take("num_experts_per_tok", "num_experts_per_tok")
    take("moe_intermediate_size", "moe_intermediate_size")
    take("shared_expert_intermediate_size", "shared_expert_intermediate_size")
    take("norm_topk_prob", "norm_topk_prob")
    take("hc_count", "hc_count")
    take("hc_lowrank", "hc_lowrank")
    take("ple_layer_ids", "ple_layer_ids")
    take("ple_embed_dim", "ple_embed_dim")
    take("ple_conv_kernel_size", "ple_conv_kernel_size")
    take("ngram_size", "ngram_size")
    take("heads_per_ngram", "heads_per_ngram")
    take("split_ngram_parts", "split_ngram_parts")
    take("hidden_act", "hidden_act")
    take("output_gate_type", "output_gate_type")
    take("eos_token_id", "eos_token_id")
    # indexer: nested block or flat keys depending on the writer
    indexer = text.get("indexer") or {}
    cfg.indexer_n_heads = _first(indexer, "n_heads", "num_heads", default=None) or _first(
        text, "indexer_n_heads", default=cfg.indexer_n_heads
    )
    cfg.indexer_head_dim = _first(indexer, "head_dim", default=None) or _first(
        text, "indexer_head_dim", default=cfg.indexer_head_dim
    )
    cfg.indexer_budget = _first(indexer, "budget", "index_topk", default=None) or _first(
        text, "indexer_budget", default=cfg.indexer_budget
    )
    cfg.indexer_compress_ratio = _first(indexer, "compress_ratio", default=None) or _first(
        text, "indexer_compress_ratio", default=cfg.indexer_compress_ratio
    )
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    cfg.rope_theta = _first(rope, "rope_theta", default=None) or _first(
        text, "rope_theta", default=cfg.rope_theta
    )
    cfg.partial_rotary_factor = _first(
        rope, "partial_rotary_factor", default=None
    ) or _first(text, "partial_rotary_factor", default=cfg.partial_rotary_factor)
    raw_types = text.get("layer_types")
    if raw_types:
        cfg.layer_types = [
            "linear_attention" if t in ("linear_attention", "gated_delta", "linear") else "full_attention"
            for t in raw_types
        ]
    return cfg
