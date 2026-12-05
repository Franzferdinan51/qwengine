"""Command line: generate / bench / serve.

Defaults point at the verified fleet assets (P0 inventory):
  model   /Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4
  drafter /Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-Dflash2  (PRISTINE)
  mtp     /Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-MLX-mxfp4-mtp
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .generate import Engine, SamplingParams, as_token_ids

DEFAULT_MODEL = "/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4"
DEFAULT_DRAFTER = "/Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-Dflash2"
DEFAULT_MTP = "/Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-MLX-mxfp4-mtp"


def _load_engine(args) -> Engine:
    engine = Engine(args.model)
    engine.load()
    return engine


def _make_generator(args, engine):
    spec = args.spec
    if spec == "none":
        return None
    if spec == "dflash":
        from .dflash import DFlash2Drafter, DFlashGenerator

        drafter = DFlash2Drafter(args.drafter, engine.model)
        return DFlashGenerator(engine, drafter, block_size=args.block_size)
    if spec == "mtp":
        from .mtp import MTPGenerator, MTPHead

        head = MTPHead(args.mtp, engine.model, engine.cfg)
        return MTPGenerator(engine, head)
    if spec == "auto":
        from .autogen import AutoGenerator
        from .mtp import MTPHead

        head = MTPHead(args.mtp, engine.model, engine.cfg) if Path(args.mtp).exists() else None
        return AutoGenerator(engine, head)
    raise ValueError(spec)


def cmd_generate(args) -> int:
    engine = _load_engine(args)
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    prompt_ids = as_token_ids(
        engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
    )
    gen = _make_generator(args, engine)
    if gen is None:
        tokens = list(
            engine.generate(prompt_ids, max_tokens=args.max_tokens, params=params)
        )
    elif args.spec == "dflash":
        if params.temperature != 0.0:
            print("note: DFlash2 is greedy-only; temperature ignored")
        tokens, stats = gen.generate(prompt_ids, max_tokens=args.max_tokens)
        print(f"\n[spec=dflash rounds={stats.rounds} tok/round={stats.tokens_per_round:.2f}]")
    else:
        tokens, stats = gen.generate(prompt_ids, max_tokens=args.max_tokens, params=params)
        print(f"\n[spec={args.spec} rounds={stats.rounds} tok/round={stats.tokens_per_round:.2f}]")
    print(engine.tokenizer.decode(tokens, skip_special_tokens=True))
    return 0


def cmd_bench(args) -> int:
    """Sustained decode bench: fixed prompt, greedy, N tokens, tok/s."""
    engine = _load_engine(args)
    prompt_ids = as_token_ids(
        engine.tokenizer.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            tokenize=True,
        )
    )
    gen = _make_generator(args, engine)
    params = SamplingParams(temperature=0.0)
    t0 = time.perf_counter()
    if gen is None:
        tokens = list(engine.generate(prompt_ids, max_tokens=args.tokens, params=params))
        rounds = None
    elif args.spec == "dflash":
        tokens, stats = gen.generate(prompt_ids, max_tokens=args.tokens)
        rounds = stats.tokens_per_round
    else:
        tokens, stats = gen.generate(prompt_ids, max_tokens=args.tokens, params=params)
        rounds = stats.tokens_per_round
    dt = time.perf_counter() - t0
    print(
        f"spec={args.spec} tokens={len(tokens)} total_s={dt:.2f} "
        f"tok_s={len(tokens) / dt:.1f}"
        + (f" tok_per_round={rounds:.2f}" if rounds else "")
    )
    return 0


def cmd_serve(args) -> int:
    from .server import Backend, serve

    def factory():
        # Runs inside the backend's MLX worker thread: MLX arrays are
        # tied to their creating thread, so the model must be loaded
        # in the same thread that will run every generation.
        engine = _load_engine(args)
        drafter = None
        head = None
        if args.spec in ("dflash", "auto") and Path(args.drafter).exists():
            from .dflash import DFlash2Drafter

            drafter = DFlash2Drafter(args.drafter, engine.model)
        if args.spec in ("mtp", "auto") and Path(args.mtp).exists():
            from .mtp import MTPHead

            head = MTPHead(args.mtp, engine.model, engine.cfg)
        return engine, drafter, head

    backend = Backend(
        None,
        spec=args.spec,
        block_size=args.block_size,
        factory=factory,
        model_id=Path(args.model).name,
    )
    serve(backend, host=args.host, port=args.port)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="qwen4mac")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--drafter", default=DEFAULT_DRAFTER)
    parser.add_argument("--mtp", default=DEFAULT_MTP)
    parser.add_argument("--spec", default="none", choices=["none", "dflash", "mtp", "auto"])
    parser.add_argument("--block-size", type=int, default=8)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate")
    p.add_argument("prompt")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0)
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("bench")
    p.add_argument("--prompt", default="Write a detailed explanation of how a hash table works, with examples.")
    p.add_argument("--tokens", type=int, default=2000)
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("serve")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8004)
    p.set_defaults(fn=cmd_serve)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
