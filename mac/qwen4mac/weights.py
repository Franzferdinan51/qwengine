"""Weight containers and the checkpoint loader.

The checkpoint is already MLX-native: MXFP4 (packed uint32 + E8M0 scales,
group 32) for almost everything, 8-bit affine (group 64, with biases) for the
MoE router gates. Containers wrap those raw tensors and run them through
``mx.quantized_matmul`` / ``mx.gather_qmm`` so weights are never dequantized
wholesale (the checkpoint stays ~30 GB, mmap-backed).
"""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Dict, Optional

import mlx.core as mx


class QLinear:
    """A quantized linear: y = x @ W^T (+ bias), W stored packed."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: Optional[mx.array] = None,
        group_size: int = 32,
        bits: int = 4,
        mode: str = "mxfp4",
    ):
        self.weight = weight
        self.scales = scales
        self.biases = biases
        self.group_size = group_size
        self.bits = bits
        self.mode = mode

    @property
    def output_dims(self) -> int:
        return self.weight.shape[0]

    @property
    def input_dims(self) -> int:
        return self.scales.shape[-1] * self.group_size

    def __call__(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )


class QSwitchLinear:
    """Quantized per-expert linear used by SwitchGLU: (E, out, in) packed."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        group_size: int = 32,
        bits: int = 4,
        mode: str = "mxfp4",
    ):
        self.weight = weight
        self.scales = scales
        self.group_size = group_size
        self.bits = bits
        self.mode = mode

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: (..., 1, in) expanded per token; indices: (..., k)
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            None,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=False,
        )


class DenseSwitchLinear:
    """Unquantized per-expert linear (the MTP head's BF16 switch MLP)."""

    def __init__(self, weight: mx.array):
        self.weight = weight  # (E, out, in)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # x: (..., 1, in) expanded per token; indices: (..., k)
        w = self.weight[indices]  # (..., k, out, in)
        return mx.matmul(x, mx.swapaxes(w, -1, -2))  # (..., k, 1, out)


class DenseLinear:
    """A small linear dequantized once at load (affine router gates)."""

    def __init__(self, weight: mx.array):
        self.weight = weight  # (out, in) float

    def __call__(self, x: mx.array) -> mx.array:
        return x @ self.weight.T


class QEmbedding:
    """Quantized embedding / table lookup: gather packed rows, dequantize."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        group_size: int = 32,
        bits: int = 4,
        mode: str = "mxfp4",
    ):
        self.weight = weight
        self.scales = scales
        self.group_size = group_size
        self.bits = bits
        self.mode = mode

    def __call__(self, indices: mx.array) -> mx.array:
        w = self.weight[indices]
        s = self.scales[indices]
        return mx.dequantize(
            w,
            s,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )


def _quant_spec(cfg: dict, key: str) -> dict:
    """Per-tensor quantization spec from the checkpoint config."""
    quant = cfg.get("quantization") or cfg.get("quantization_config") or {}
    per_tensor = quant.get("quantization", quant)
    spec = {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    if isinstance(per_tensor, dict):
        for pattern, s in per_tensor.items():
            if pattern == key or key.endswith(pattern) or pattern in key:
                if isinstance(s, dict):
                    spec.update(s)
    return spec


def load_checkpoint(model_path: str | Path) -> Dict[str, mx.array]:
    """Load all language-model tensors (vision tower dropped), lazily.

    Keys are returned with the ``language_model.`` prefix stripped, e.g.
    ``model.layers.0.self_attn.q_proj.weight`` and ``lm_head.weight``.
    """
    model_path = Path(model_path)
    weights: Dict[str, mx.array] = {}
    for shard in sorted(glob.glob(str(model_path / "model-*.safetensors"))):
        weights.update(mx.load(shard))
    single = model_path / "model.safetensors"
    if single.exists():
        weights.update(mx.load(str(single)))
    out = {}
    for key, value in weights.items():
        if key.startswith("vision_tower.") or key.startswith("multi_modal_projector."):
            continue
        if key.startswith("language_model."):
            key = key[len("language_model."):]
        out[key] = value
    return out


def qlinear(tree: Dict[str, mx.array], prefix: str, spec: Optional[dict] = None) -> QLinear:
    spec = spec or {"bits": 4, "group_size": 32, "mode": "mxfp4"}
    return QLinear(
        tree[prefix + ".weight"],
        tree[prefix + ".scales"],
        tree.get(prefix + ".biases"),
        group_size=spec["group_size"],
        bits=spec["bits"],
        mode=spec["mode"],
    )


def dense_linear(tree: Dict[str, mx.array], prefix: str) -> DenseLinear:
    """Dequantize an affine-quantized linear (router gates) to bf16."""
    w = tree[prefix + ".weight"]
    s = tree[prefix + ".scales"]
    b = tree.get(prefix + ".biases")
    weight = mx.dequantize(w, s, b, group_size=64, bits=8, mode="affine")
    return DenseLinear(weight.astype(mx.bfloat16))
