"""Generation engine: prefill + decode over Qwen4Model, with sampling.

P2 scope: a straightforward step loop (one forward per token). The
speculative drivers (DFlash2 / MTP / lookup) live in dflash.py / mtp.py
and reuse the same forward + cache machinery.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, List, Optional

import mlx.core as mx

from .config import TextConfig, load_text_config
from .model import Qwen4Model
from .weights import load_checkpoint


@dataclass
class SamplingParams:
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    top_k: int = 0
    repetition_penalty: float = 1.0
    repetition_context: int = 64


def apply_repetition_penalty(logits: mx.array, history: List[int], penalty: float, context: int) -> mx.array:
    if penalty == 1.0 or not history:
        return logits
    recent = list(dict.fromkeys(history[-context:]))
    idx = mx.array(recent, dtype=mx.int32)
    vals = logits[:, idx]
    adjusted = mx.where(vals > 0, vals / penalty, vals * penalty)
    return logits.at[:, idx].add(adjusted - vals)


def sample_token(logits: mx.array, params: SamplingParams, history: List[int]) -> mx.array:
    """logits: (1, vocab) -> (1,) int32 token."""
    logits = apply_repetition_penalty(
        logits.astype(mx.float32), history, params.repetition_penalty, params.repetition_context
    )
    if params.temperature == 0.0:
        return mx.argmax(logits, axis=-1)
    logits = logits / params.temperature
    if params.top_k > 0:
        kth = mx.topk(logits, k=params.top_k, axis=-1)[:, -1:]
        logits = mx.where(logits < kth, -mx.inf, logits)
    if params.top_p < 1.0:
        probs = mx.softmax(logits, axis=-1)
        sorted_probs = mx.sort(probs, axis=-1)[:, ::-1]
        cumsum = mx.cumsum(sorted_probs, axis=-1)
        keep_sorted = cumsum - sorted_probs < params.top_p
        cutoff_idx = mx.sum(keep_sorted, axis=-1, keepdims=True) - 1
        threshold = mx.take_along_axis(sorted_probs, cutoff_idx, axis=-1)
        logits = mx.where(probs < threshold, -mx.inf, logits)
    return mx.random.categorical(logits)



def as_token_ids(encoded) -> List[int]:
    """Normalize tokenizer output to a flat List[int].

    transformers >= 5 returns a BatchEncoding from apply_chat_template
    (older versions return List[int]; tokenizers returns an Encoding).
    All shapes are flattened to plain ints here.
    """
    if hasattr(encoded, 'input_ids'):
        encoded = encoded.input_ids
    if hasattr(encoded, 'ids'):
        encoded = encoded.ids
    ids = list(encoded)
    if ids and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    return [int(t) for t in ids]

class Engine:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.cfg: TextConfig = load_text_config(model_path)
        self.model: Optional[Qwen4Model] = None
        self._tokenizer = None

    def load(self) -> "Engine":
        # Bound MLX's allocator cache pool: uncapped, the pool grows to
        # ~30 GB during long prefills (freed transient blocks are kept),
        # doubling the process footprint and tripping macOS jetsam on
        # 55K-token prefills even though active memory stays ~31 GB.
        # 8 GiB is ample for decode-step block reuse.
        mx.set_cache_limit(8 * 1024**3)
        tree = load_checkpoint(self.model_path)
        self.model = Qwen4Model(self.cfg, tree)
        mx.eval(tree["lm_head.weight"])
        return self

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
        return self._tokenizer

    def new_cache(self) -> dict:
        return self.model.new_cache()

    def prefill(self, cache: dict, prompt_ids: List[int], chunk: int = 512) -> mx.array:
        """Run the prompt through the trunk; return last-position logits."""
        logits = None
        for start in range(0, len(prompt_ids), chunk):
            part = prompt_ids[start : start + chunk]
            ids = mx.array([part], dtype=mx.int32)
            logits, _ = self.model(ids, cache)
            mx.eval(logits)
        return logits[:, -1]

    def generate(
        self,
        prompt_ids: List[int],
        max_tokens: int = 256,
        params: Optional[SamplingParams] = None,
        eos_ids: Optional[List[int]] = None,
        on_token: Optional[Callable[[int], None]] = None,
    ) -> Iterator[int]:
        params = params or SamplingParams()
        eos_ids = eos_ids if eos_ids is not None else [self.cfg.eos_token_id]
        cache = self.new_cache()
        logits = self.prefill(cache, prompt_ids)
        history = list(prompt_ids)
        for _ in range(max_tokens):
            token = sample_token(logits, params, history)
            mx.eval(token)
            tok = int(token.item())
            history.append(tok)
            if on_token is not None:
                on_token(tok)
            yield tok
            if tok in eos_ids:
                break
            logits, _ = self.model(mx.array([[tok]], dtype=mx.int32), cache)
            logits = logits[:, -1]

    def generate_text(
        self,
        prompt: str,
        max_tokens: int = 256,
        params: Optional[SamplingParams] = None,
        use_chat_template: bool = True,
    ) -> str:
        if use_chat_template:
            ids = as_token_ids(
                self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=True,
                )
            )
        else:
            ids = as_token_ids(self.tokenizer.encode(prompt))
        tokens = list(self.generate(ids, max_tokens=max_tokens, params=params))
        return self.tokenizer.decode(tokens, skip_special_tokens=True)


@dataclass
class BenchResult:
    tokens: int
    seconds: float
    prefill_seconds: float

    @property
    def decode_tok_s(self) -> float:
        return self.tokens / max(self.seconds - self.prefill_seconds, 1e-9)


def bench_decode(
    engine: Engine, prompt_ids: List[int], max_tokens: int = 2000
) -> BenchResult:
    cache = engine.new_cache()
    t0 = time.perf_counter()
    logits = engine.prefill(cache, prompt_ids)
    t1 = time.perf_counter()
    params = SamplingParams(temperature=0.0)
    history = list(prompt_ids)
    n = 0
    for _ in range(max_tokens):
        token = sample_token(logits, params, history)
        mx.eval(token)
        history.append(int(token.item()))
        n += 1
        logits, _ = engine.model(mx.array([[history[-1]]], dtype=mx.int32), cache)
        logits = logits[:, -1]
    mx.eval(logits)
    t2 = time.perf_counter()
    return BenchResult(tokens=n, seconds=t2 - t0, prefill_seconds=t1 - t0)
