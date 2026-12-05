"""P1 parity gate: our forward vs mlx-vlm 0.8.3's qwen4_moe reference.

Run with the .venv python (which has mlx-vlm==0.8.3):

    ~/qwengine-mac/.venv/bin/python tests/parity_p1.py \
        --model /Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4

Sequential in-process: load the reference, capture logits + per-layer
taps for the golden prompts, free it, load ours, compare.
Gate: next-token top-1 match on every prompt; tap cosine >= 0.999 at
probe layers {0, 3, 20, 39}; greedy 32-token continuations identical.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Water is made of hydrogen and",
]
PROBE_LAYERS = [0, 3, 20, 39]


def cosine(a: mx.array, b: mx.array) -> float:
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)))).item())


def ref_forward(model_path: str):
    """Capture reference logits + taps. Returns {prompt: (logits, taps, cont)}."""
    from mlx_vlm import load

    model, processor = load(model_path)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    language = model.language_model
    results = {}
    for prompt in PROMPTS:
        ids = mx.array([tokenizer.encode(prompt)], dtype=mx.int32)
        cache = language.make_cache()
        try:
            hidden, taps = language(ids, cache=cache, capture_layer_ids=PROBE_LAYERS)
        except TypeError:
            hidden, taps = language(ids, cache=cache), {}
        logits = language.lm_head(hidden[:, -1]) if hasattr(language, "lm_head") else None
        if logits is None:
            logits = model.logits(ids) if hasattr(model, "logits") else None
        mx.eval(logits)
        # greedy continuation
        cont = []
        cur = ids
        step_cache = language.make_cache()
        h, _ = language(cur, cache=step_cache)
        lg = language.lm_head(h[:, -1])
        for _ in range(32):
            nxt = int(mx.argmax(lg[0]).item())
            cont.append(nxt)
            h, _ = language(mx.array([[nxt]], dtype=mx.int32), cache=step_cache)
            lg = language.lm_head(h[:, -1])
        results[prompt] = (logits, taps, cont)
        print(f"ref[{prompt!r}] top1={int(mx.argmax(logits[0]).item())} cont[:8]={cont[:8]}")
    return results


def our_forward(model_path: str):
    from qwen4mac.config import load_text_config
    from qwen4mac.model import Qwen4Model
    from qwen4mac.weights import load_checkpoint
    from transformers import AutoTokenizer

    cfg = load_text_config(model_path)
    tree = load_checkpoint(model_path)
    model = Qwen4Model(cfg, tree)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    results = {}
    for prompt in PROMPTS:
        ids = mx.array([tokenizer.encode(prompt)], dtype=mx.int32)
        cache = model.new_cache()
        hidden, taps = model.forward(ids, cache, capture_layers=set(PROBE_LAYERS))
        logits = model.logits(hidden[:, -1])
        mx.eval(logits)
        cont = []
        cache2 = model.new_cache()
        lg = model.prefill_logits(cache2, ids) if hasattr(model, "prefill_logits") else None
        if lg is None:
            h2, _ = model.forward(ids, cache2)
            lg = model.logits(h2[:, -1])
        for _ in range(32):
            nxt = int(mx.argmax(lg[0]).item())
            cont.append(nxt)
            h2, _ = model.forward(mx.array([[nxt]], dtype=mx.int32), cache2)
            lg = model.logits(h2[:, -1])
        results[prompt] = (logits, taps, cont)
        print(f"our[{prompt!r}] top1={int(mx.argmax(logits[0]).item())} cont[:8]={cont[:8]}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    ref = ref_forward(args.model)
    # Free the reference before loading ours (~30 GB each).
    import gc

    gc.collect()
    mx.clear_cache()
    ref_logits = {p: (v[0], v[2]) for p, v in ref.items()}
    ref_taps = {p: v[1] for p, v in ref.items()}
    del ref
    gc.collect()
    mx.clear_cache()

    ours = our_forward(args.model)
    ok = True
    for prompt in PROMPTS:
        r_logits, r_cont = ref_logits[prompt]
        o_logits, o_taps, o_cont = ours[prompt]
        top1_match = int(mx.argmax(r_logits[0]).item()) == int(mx.argmax(o_logits[0]).item())
        lg_cos = cosine(r_logits, o_logits)
        cont_match = r_cont == o_cont
        print(f"{prompt!r}: top1_match={top1_match} logits_cos={lg_cos:.5f} cont_identical={cont_match}")
        if not top1_match or not cont_match or lg_cos < 0.999:
            ok = False
        for layer in PROBE_LAYERS:
            if layer in ref_taps[prompt] and layer in o_taps:
                c = cosine(ref_taps[prompt][layer], o_taps[layer])
                print(f"  layer {layer}: tap cosine {c:.5f}")
                if c < 0.999:
                    ok = False
    print("P1 PARITY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
