"""P1 parity gate: our trunk vs mlx-vlm 0.8.3's qwen4_moe reference.

Run with the parity venv python (has mlx-vlm==0.8.3):

    ~/qwengine-mac/.venv/bin/python tests/parity_p1.py

Gate: for each golden prompt — top-1 next-token match, logits cosine
>= 0.999, per-layer tap cosine >= 0.999 at layers 0/3/20/39, and a
32-token greedy continuation identical to the reference's.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

GOLDEN = [
    "The capital of France is",
    "def fibonacci(n):",
    "Water is made of hydrogen and",
]
PROBE_LAYERS = [0, 3, 20, 39]


def cosine(a, b) -> float:
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)))).item())


def ref_forward(model_path: str, prompts):
    from mlx_vlm.utils import load_model

    model, processor = load_model(model_path)
    language = model.language_model
    trunk = language.model
    out = {}
    for prompt in prompts:
        ids_list = processor.tokenizer.encode(prompt)
        cache = language.make_cache()
        sink: list = []
        hidden = trunk(
            mx.array([ids_list]),
            cache=cache,
            capture_layer_ids=PROBE_LAYERS,
            hidden_sink=sink,
        )
        logits = language.lm_head(hidden)[:, -1]
        mx.eval(logits, *sink)
        taps = {layer: sink[i][0, -1] for i, layer in enumerate(PROBE_LAYERS)}
        # Greedy continuation on the reference's own cache.
        cont = []
        cur = logits
        for _ in range(32):
            tok = int(mx.argmax(cur, axis=-1).item())
            cont.append(tok)
            hidden = trunk(mx.array([[tok]]), cache=cache)
            cur = language.lm_head(hidden)[:, -1]
            mx.eval(cur)
        out[prompt] = {
            "ids": ids_list,
            "logits": logits[0],
            "taps": taps,
            "continuation": cont,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4",
    )
    args = parser.parse_args()

    ref = ref_forward(args.model, GOLDEN)
    import gc

    gc.collect()
    mx.clear_cache()

    # Our forward: Qwen4Model returns (final_hidden, taps) when capture
    # is requested; apply lm_head here.
    from qwen4mac.generate import Engine, SamplingParams

    engine = Engine(args.model)
    engine.load()
    ok = True
    for prompt in GOLDEN:
        ids = ref[prompt]["ids"]
        cache = engine.new_cache()
        hidden, taps = engine.model.forward(
            mx.array([ids], dtype=mx.int32), cache, capture_layers=set(PROBE_LAYERS)
        )
        logits = engine.model.lm_head(hidden)[:, -1]
        mx.eval(logits)
        top1_match = int(mx.argmax(logits, axis=-1).item()) == int(
            mx.argmax(ref[prompt]["logits"], axis=-1).item()
        )
        lcos = cosine(logits[0], ref[prompt]["logits"])
        tap_line = []
        for layer in PROBE_LAYERS:
            c = cosine(taps[layer][0, -1], ref[prompt]["taps"][layer])
            tap_line.append(f"L{layer}={c:.5f}")
            ok = ok and c >= 0.999
        cont = list(engine.generate(ids, max_tokens=32, params=SamplingParams()))
        cont_match = cont == ref[prompt]["continuation"]
        print(
            f"{prompt!r}: top1={top1_match} logits_cos={lcos:.5f} "
            f"taps[{', '.join(tap_line)}] continuation_identical={cont_match}"
        )
        ok = ok and top1_match and lcos >= 0.999 and cont_match
    print("P1 PARITY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
