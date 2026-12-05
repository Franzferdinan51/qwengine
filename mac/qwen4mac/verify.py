"""Speculative verify rounds over the target model.

One round feeds [anchor] + drafts in a single width-(1+k) forward,
compares the target's predictions against the drafts, commits the
accepted prefix plus one fresh token, and trims every layer's cache
back to exactly the committed prefix (see Qwen4Model.trim_cache).

Greedy rounds are exact: the committed sequence equals plain greedy
decode. Sampled rounds implement the standard speculative-sampling
acceptance rule (accept draft i with probability min(1, p_i/q_i),
resample rejections from norm(max(0, p_i - q_i))), which preserves the
target distribution exactly.
"""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import mlx.core as mx

from .model import Qwen4Model


def _begin_record(model: Qwen4Model, cache: dict) -> None:
    for layer, entry in zip(model.layers, cache["layers"]):
        if layer.is_linear:
            entry["record"] = True


def _end_record(cache: dict) -> None:
    for entry in cache["layers"]:
        entry.pop("record", None)


def verify_round_greedy(
    model: Qwen4Model,
    cache: dict,
    anchor: int,
    drafts: List[int],
    capture_layers: Optional[Set[int]] = None,
    capture_pre_mixer: bool = False,
) -> Tuple[List[int], int, mx.array, dict]:
    """Returns (committed, accepted, logits, taps).

    committed = drafts[:accepted] + [bonus]; the bonus is the target's
    own prediction at the first rejected position (or after the last
    draft when all are accepted). taps align with the block positions
    [anchor] + drafts.
    """
    offset_before = cache["offset"]
    _begin_record(model, cache)
    ids = mx.array([[anchor] + list(drafts)], dtype=mx.int32)
    hidden, taps = model.forward(
        ids, cache, capture_layers=capture_layers, capture_pre_mixer=capture_pre_mixer
    )
    logits = model.logits(hidden)
    mx.eval(logits)
    _end_record(cache)
    preds = [int(t) for t in mx.argmax(logits[0], axis=-1).tolist()]
    accepted = 0
    while accepted < len(drafts) and preds[accepted] == drafts[accepted]:
        accepted += 1
    bonus = preds[accepted]
    model.trim_cache(cache, offset_before, offset_before + 1 + accepted)
    committed = list(drafts[:accepted]) + [bonus]
    return committed, accepted, logits, taps


def verify_round_sampled(
    model: Qwen4Model,
    cache: dict,
    anchor: int,
    drafts: List[int],
    draft_logprobs: mx.array,
    temperature: float = 1.0,
    capture_layers: Optional[Set[int]] = None,
    capture_pre_mixer: bool = False,
) -> Tuple[List[int], int, mx.array, dict]:
    """Speculative sampling. draft_logprobs: (k, vocab) log q_i at the
    same temperature as the target distribution.

    Returns (committed, accepted, logits, taps) with the same contract
    as the greedy round.
    """
    offset_before = cache["offset"]
    _begin_record(model, cache)
    ids = mx.array([[anchor] + list(drafts)], dtype=mx.int32)
    hidden, taps = model.forward(
        ids, cache, capture_layers=capture_layers, capture_pre_mixer=capture_pre_mixer
    )
    logits = model.logits(hidden).astype(mx.float32)
    mx.eval(logits)
    _end_record(cache)
    logp = mx.log_softmax(logits[0] / temperature, axis=-1)  # (T, V)
    k = len(drafts)
    accepted = 0
    bonus: Optional[int] = None
    for i in range(k):
        p_i = logp[i]
        q_i = draft_logprobs[i]
        d = drafts[i]
        ratio = float(mx.exp(p_i[d] - q_i[d]).item())
        if float(mx.random.uniform().item()) < min(1.0, ratio):
            accepted += 1
            continue
        diff = mx.maximum(mx.exp(p_i) - mx.exp(q_i), 0.0)
        diff = diff / diff.sum()
        bonus = int(mx.random.categorical(mx.log(diff + 1e-12)).item())
        break
    if bonus is None:
        bonus = int(mx.random.categorical(logp[k]).item())
    model.trim_cache(cache, offset_before, offset_before + 1 + accepted)
    committed = list(drafts[:accepted]) + [bonus]
    return committed, accepted, logits, taps
