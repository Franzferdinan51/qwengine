"""Phase gate scripts P2-P7 (run on the Mac with the Studio python).

    ~/.unsloth/studio/unsloth_studio/bin/python tests/gates.py p2
    ... p3 / p4 / p5 / p7

Each prints PASS/FAIL lines and exits non-zero on failure. Every gate
loads the real checkpoint; check free RAM first (the load is ~30 GB).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mlx.core as mx

MODEL = "/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4"
DRAFTER = "/Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-Dflash2"
MTP = "/Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-MLX-mxfp4-mtp"

GOLDEN = [
    "The capital of France is",
    "def fibonacci(n):",
    "Water is made of hydrogen and",
]


from qwen4mac.generate import as_token_ids


def load_engine():
    from qwen4mac.generate import Engine

    engine = Engine(MODEL)
    engine.load()
    return engine


def chat_ids(engine, text: str):
    from qwen4mac.generate import as_token_ids

    return as_token_ids(
        engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True
        )
    )


def plain_greedy(engine, prompt_ids, n):
    from qwen4mac.generate import SamplingParams

    return list(engine.generate(prompt_ids, max_tokens=n, params=SamplingParams()))


def gate_p2() -> int:
    from qwen4mac.generate import SamplingParams, bench_decode

    engine = load_engine()
    ok = True
    for q, expect in [("What is 391 + 248?", "639"), ("What is 27 * 13?", "351")]:
        text = engine.generate_text(q, max_tokens=200, params=SamplingParams())
        hit = expect in text
        print(f"math {q!r} -> ...{text[-80:]!r} contains {expect}: {hit}")
        ok = ok and hit
    ids = chat_ids(engine, "Explain photosynthesis in two sentences.")
    result = bench_decode(engine, ids, max_tokens=200)
    print(f"plain decode bench: {result.decode_tok_s:.1f} tok/s over {result.tokens} tokens")
    text = engine.tokenizer.decode(
        plain_greedy(engine, ids, 60), skip_special_tokens=True
    )
    print("sample generation:", text[:200].replace("\n", " "))
    print("P2:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def gate_p3() -> int:
    from qwen4mac.generate import SamplingParams
    from qwen4mac.model import Qwen4Model

    engine = load_engine()
    ok = True
    filler = "The garden behind the house has rows of tomatoes, peppers, and beans. " * 30
    needle = "The secret code is BLUE-7391. Remember it carefully. "
    for target_len, label in [(8000, "8K"), (32000, "32K")]:
        reps = max(1, target_len // (len(filler.split()) + len(needle.split())))
        body = (filler * reps)[: target_len * 4]
        text_prompt = body + needle + body + f"\nQuestion: what is the secret code mentioned above? Answer with just the code."
        ids = as_token_ids(engine.tokenizer.encode(text_prompt))
        print(f"{label}: prompt tokens {len(ids)}")
        out = engine.generate_text(
            text_prompt, max_tokens=60, params=SamplingParams(), use_chat_template=False
        )
        hit = "BLUE-7391" in out
        print(f"{label} needle found: {hit} (answer: {out[:80]!r})")
        ok = ok and hit
    # Snapshot -> restore determinism.
    ids = chat_ids(engine, "Count from 1 to 50, comma separated.")
    cache = engine.new_cache()
    logits = engine.prefill(cache, ids)
    from qwen4mac.generate import sample_token

    params = SamplingParams()
    toks = []
    snap = None
    for i in range(40):
        tok = int(sample_token(logits, params, ids + toks).item())
        toks.append(tok)
        if i == 19:
            snap = Qwen4Model.snapshot(cache)
            snap_logits = logits
        logits, _ = engine.model(mx.array([[tok]], dtype=mx.int32), cache)
        logits = logits[:, -1]
    Qwen4Model.restore(cache, snap)
    logits = snap_logits
    toks2 = []
    for i in range(20):
        tok = int(sample_token(logits, params, ids + toks[:20] + toks2).item())
        toks2.append(tok)
        logits, _ = engine.model(mx.array([[tok]], dtype=mx.int32), cache)
        logits = logits[:, -1]
    same = toks2 == toks[19:39]
    print(f"snapshot/restore continuation identical: {same}")
    ok = ok and same
    print("P3:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def gate_p4() -> int:
    from qwen4mac.dflash import DFlash2Drafter, DFlashGenerator
    from qwen4mac.generate import SamplingParams

    engine = load_engine()
    drafter = DFlash2Drafter(DRAFTER, engine.model)
    gen = DFlashGenerator(engine, drafter, block_size=8)
    ok = True
    for prompt in GOLDEN:
        ids = as_token_ids(engine.tokenizer.encode(prompt))
        plain = plain_greedy(engine, ids, 200)
        spec, stats = gen.generate(ids, max_tokens=200)
        same = plain == spec
        print(
            f"{prompt!r}: identical={same} tok/round={stats.tokens_per_round:.2f} "
            f"accept={stats.accepted}/{stats.offered}"
        )
        ok = ok and same
    ids = chat_ids(engine, "Write a Python function that computes the nth Fibonacci number, with a docstring and example usage.")
    t0 = time.perf_counter()
    tokens, stats = gen.generate(ids, max_tokens=2000)
    dt = time.perf_counter() - t0
    print(
        f"sustained: {len(tokens)} tokens in {dt:.1f}s = {len(tokens)/dt:.1f} tok/s "
        f"(tok/round {stats.tokens_per_round:.2f})"
    )
    print("P4 gate (>203 tok/s sustained, identical greedy):", "PASS" if ok and len(tokens) / dt > 203 else "FAIL")
    return 0 if (ok and len(tokens) / dt > 203) else 1


def gate_p5() -> int:
    from qwen4mac.autogen import AutoGenerator
    from qwen4mac.generate import SamplingParams
    from qwen4mac.mtp import MTPGenerator, MTPHead
    from qwen4mac.speculation import Source

    engine = load_engine()
    head = MTPHead(MTP, engine.model, engine.cfg)
    gen = MTPGenerator(engine, head)
    ok = True
    for prompt in GOLDEN:
        ids = as_token_ids(engine.tokenizer.encode(prompt))
        plain = plain_greedy(engine, ids, 200)
        spec, stats = gen.generate(ids, max_tokens=200, params=SamplingParams())
        same = plain == spec
        print(f"mtp {prompt!r}: identical={same} tok/round={stats.tokens_per_round:.2f}")
        ok = ok and same
    auto = AutoGenerator(engine, head)
    ids = chat_ids(engine, "Write a haiku about autumn leaves, then explain it in one sentence. Then repeat the haiku exactly.")
    tokens, stats = auto.generate(ids, max_tokens=300, params=SamplingParams())
    decisions = {s.name: auto.controller.stats[s].decisions for s in Source}
    print(f"auto: tokens={len(tokens)} decisions={decisions} tok/round={stats.tokens_per_round:.2f}")
    print("P5:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def gate_p7(port: int = 18004) -> int:
    import json
    import subprocess
    import urllib.request

    proc = subprocess.Popen(
        [
            sys.executable, "-m", "qwen4mac.cli", "--spec", "auto", "serve",
            "--host", "127.0.0.1", "--port", str(port),
        ],
        cwd=str(Path(__file__).resolve().parent.parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 600
        while True:
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as r:
                    health = json.loads(r.read())
                break
            except Exception:
                if time.time() > deadline:
                    raise RuntimeError("server did not come up")
                time.sleep(5)
        print("health:", health)
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as r:
            models = json.loads(r.read())
        print("models:", [m["id"] for m in models["data"]])
        payload = {
            "model": models["data"][0]["id"],
            "messages": [{"role": "user", "content": "What is 391 + 248?"}],
            "max_tokens": 120,
            "temperature": 0,
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as r:
            resp = json.loads(r.read())
        content = resp["choices"][0]["message"]["content"] or ""
        print("chat answer tail:", content[-60:], "| timings:", resp.get("timings"))
        ok = "639" in content
        # Streaming round-trip.
        payload["stream"] = True
        payload["messages"] = [{"role": "user", "content": "Say hello in exactly three words."}]
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        chunks = 0
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if line.startswith(b"data: ") and b"[DONE]" not in line:
                    chunks += 1
        print("stream chunks:", chunks)
        ok = ok and chunks > 2
        print("P7:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("gate", choices=["p2", "p3", "p4", "p5", "p7"])
    args = parser.parse_args()
    return {"p2": gate_p2, "p3": gate_p3, "p4": gate_p4, "p5": gate_p5, "p7": gate_p7}[args.gate]()


if __name__ == "__main__":
    raise SystemExit(main())
