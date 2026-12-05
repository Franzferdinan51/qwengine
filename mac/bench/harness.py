#!/usr/bin/env python3
"""
qwengine Mac port — P0 bench harness (house sustained bench).

Methodology (PORT-PLAN.md, Phase P0):
  The house baseline is a SUSTAINED generation bench, not a burst bench:
  long generations of 2,000 completion tokens, after warmup, reported as
  tokens/second. Short-burst numbers (e.g. a ~400-token run) are NOT
  comparable — the fleet's own Splash measurements showed 194.6 tok/s on a
  ~400-token burst vs ~203 tok/s sustained with the pristine drafter, and
  129-141 tok/s sustained with the wrong drafter semantics. This harness
  exists so every engine in the project (Splash, LM Studio MLX/GGUF, and
  eventually the port) is measured the same way.

  Gate from the plan: before any port code is trusted, this harness must
  reproduce Splash's ~203 tok/s sustained baseline within +/-5%.

Protocol per measurement session:
  1. Warmup: `warmup_runs` generations (default 1) at `warmup_tokens`
     (default 256) — discarded. This pays model-load / kernel-compile /
     cache-warm costs so they never pollute a measured run.
  2. Measured runs: `runs` generations (default 3) of up to `max_tokens`
     (default 2000) completion tokens each, temperature 0 (greedy) unless
     overridden. Every run is timed individually.
  3. Reporting: per-run prompt/completion token counts, TTFT, wall time,
     decode tok/s (completion tokens / time-after-first-token) and
     end-to-end tok/s (completion tokens / total time). The headline
     figure is the MEDIAN end-to-end tok/s across measured runs, with
     min/max shown — a single run is never a result.

Full-length generations: a sustained bench only means something if the
model actually generates the full token budget. With --ignore-eos the
harness asks the server to keep generating to the budget (LM Studio /
llama.cpp-style `ignore_eos`, plus `min_tokens` where accepted). Servers
that reject unknown fields get one automatic retry without them. The
actual completion-token count is always printed, so a short generation
can never masquerade as a sustained one.

Transport: streaming SSE against an OpenAI-compatible
POST {base_url}/chat/completions endpoint. Stdlib only — runs anywhere.

Examples:
  # Splash standalone serve
  python3 harness.py --base-url http://127.0.0.1:8000/v1 \
      --model qwen4-35b-a3b-splash --label splash-pristine

  # LM Studio
  python3 harness.py --base-url http://127.0.0.1:1234/v1 \
      --model qwen4-35b-a3b --label lmstudio-gguf

  # Custom prompt file, JSON results to disk
  python3 harness.py --base-url ... --model ... \
      --prompt-file prompts/coding.txt --out results/run1.json
"""

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request

DEFAULT_PROMPT = (
    "Write a long, detailed technical essay about the history and engineering "
    "of suspension bridges, from early chain bridges through modern "
    "cable-stayed designs. Cover materials, failure modes, famous examples, "
    "and the mathematics of load distribution. Be thorough and keep writing "
    "until you run out of space."
)


def stream_completion(base_url, model, prompt, max_tokens, temperature,
                      ignore_eos, timeout):
    """One streaming chat completion. Returns a dict of measurements."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        payload["ignore_eos"] = True
        payload["min_tokens"] = max_tokens

    def do_request(body):
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=timeout)

    try:
        resp = do_request(payload)
    except urllib.error.HTTPError as e:
        if e.code == 400 and ignore_eos:
            # Server rejected the extra fields; retry with the plain body.
            payload.pop("ignore_eos", None)
            payload.pop("min_tokens", None)
            resp = do_request(payload)
        else:
            raise

    t_start = time.perf_counter()
    t_first = None
    chunks = 0
    text_parts = []
    usage = None
    finish_reason = None

    with resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if t_first is None:
                t_first = time.perf_counter()
            chunks += 1
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    text_parts.append(piece)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end

    if usage and usage.get("completion_tokens") is not None:
        completion_tokens = usage["completion_tokens"]
        prompt_tokens = usage.get("prompt_tokens")
    else:
        # Fallback: one SSE chunk ~ one token is wrong under speculation
        # (a chunk can carry several tokens), so flag the estimate loudly.
        completion_tokens = chunks
        prompt_tokens = None

    total_s = t_end - t_start
    decode_s = max(t_end - t_first, 1e-9)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "token_count_source": "usage" if usage else "sse_chunks_estimate",
        "finish_reason": finish_reason,
        "ttft_s": round(t_first - t_start, 4),
        "total_s": round(total_s, 4),
        "decode_tok_s": round(completion_tokens / decode_s, 2),
        "e2e_tok_s": round(completion_tokens / total_s, 2) if total_s else 0.0,
        "text_chars": sum(len(p) for p in text_parts),
        "text_sample": "".join(text_parts)[:200],
    }


def main():
    ap = argparse.ArgumentParser(description="House sustained-generation bench")
    ap.add_argument("--base-url", required=True,
                    help="OpenAI-compatible base URL, e.g. http://127.0.0.1:1234/v1")
    ap.add_argument("--model", required=True, help="Model id as the server knows it")
    ap.add_argument("--label", default="", help="Free-text label stored in the results")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--prompt-file", default=None,
                    help="Read the prompt from this file instead of --prompt")
    ap.add_argument("--max-tokens", type=int, default=2000,
                    help="Completion-token budget per measured run (default 2000)")
    ap.add_argument("--runs", type=int, default=3, help="Measured runs (default 3)")
    ap.add_argument("--warmup-runs", type=int, default=1, help="Warmup runs (default 1)")
    ap.add_argument("--warmup-tokens", type=int, default=256,
                    help="Token budget for warmup runs (default 256)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ignore-eos", action="store_true",
                    help="Ask the server to generate the full budget (ignore_eos/min_tokens)")
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="Per-request timeout seconds (default 1800)")
    ap.add_argument("--out", default=None, help="Write full JSON results to this path")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt = f.read()

    print(f"bench: model={args.model} base_url={args.base_url} "
          f"max_tokens={args.max_tokens} runs={args.runs} "
          f"warmup={args.warmup_runs}x{args.warmup_tokens} "
          f"temperature={args.temperature} ignore_eos={args.ignore_eos}",
          file=sys.stderr)

    for i in range(args.warmup_runs):
        r = stream_completion(args.base_url, args.model, prompt,
                              args.warmup_tokens, args.temperature,
                              False, args.timeout)
        print(f"warmup {i + 1}: {r['completion_tokens']} tok, "
              f"{r['e2e_tok_s']} tok/s (discarded)", file=sys.stderr)

    results = []
    for i in range(args.runs):
        r = stream_completion(args.base_url, args.model, prompt,
                              args.max_tokens, args.temperature,
                              args.ignore_eos, args.timeout)
        results.append(r)
        print(f"run {i + 1}: completion={r['completion_tokens']} tok "
              f"prompt={r['prompt_tokens']} ttft={r['ttft_s']}s "
              f"total={r['total_s']}s decode={r['decode_tok_s']} tok/s "
              f"e2e={r['e2e_tok_s']} tok/s finish={r['finish_reason']} "
              f"count_src={r['token_count_source']}")

    e2e = [r["e2e_tok_s"] for r in results]
    dec = [r["decode_tok_s"] for r in results]
    summary = {
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "runs": len(results),
        "median_e2e_tok_s": round(statistics.median(e2e), 2),
        "mean_e2e_tok_s": round(statistics.mean(e2e), 2),
        "min_e2e_tok_s": min(e2e),
        "max_e2e_tok_s": max(e2e),
        "median_decode_tok_s": round(statistics.median(dec), 2),
        "completion_tokens_per_run": [r["completion_tokens"] for r in results],
    }
    print("\n== SUMMARY ==")
    print(f"median sustained: {summary['median_e2e_tok_s']} tok/s "
          f"(mean {summary['mean_e2e_tok_s']}, min {summary['min_e2e_tok_s']}, "
          f"max {summary['max_e2e_tok_s']})")
    print(f"median decode-only: {summary['median_decode_tok_s']} tok/s")
    print(f"completion tokens per run: {summary['completion_tokens_per_run']}")

    if args.out:
        doc = {"summary": summary, "runs_detail": results}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
        print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
