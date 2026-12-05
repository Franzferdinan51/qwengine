"""AUTO speculative generation: qwengine's full controller picture —
MTP head drafts, prompt-lookup drafts, and plain decode compete per
round under the learned cost model (P8).

Prompt lookup is a faithful port of qwengine's text/prompt_lookup: it
proposes continuations of repeated context (copied code, boilerplate,
its own earlier phrasing) at zero model cost. Lookup proposals carry a
point-mass draft distribution, which speculative sampling handles
exactly (accept with p_i(d_i), resample from p_i with d_i removed).
"""

from __future__ import annotations

import time
from typing import List, Optional

import mlx.core as mx

from .dflash import SpecStats
from .generate import Engine, SamplingParams, sample_token
from .lookup import WINDOWS, PromptLookup
from .mtp import MTPHead
from .speculation import Mode, Source, SpeculationController
from .verify import verify_round_greedy, verify_round_sampled


class AutoGenerator:
    def __init__(
        self,
        engine: Engine,
        head: Optional[MTPHead] = None,
        max_mtp: int = 3,
        max_lookup: int = 7,
    ):
        self.engine = engine
        self.head = head
        self.max_mtp = max_mtp if head is not None else 0
        self.max_lookup = max_lookup
        self.controller = SpeculationController(
            mode=Mode.AUTO, max_mtp=max(0, max_mtp), max_lookup=max_lookup
        )

    def _prefill(self, cache: dict, prompt_ids: List[int]):
        logits = None
        pre_mixer = None
        for start in range(0, len(prompt_ids), 512):
            part = prompt_ids[start : start + 512]
            hidden, taps = self.engine.model.forward(
                mx.array([part], dtype=mx.int32), cache, capture_pre_mixer=True
            )
            logits = self.engine.model.logits(hidden[:, -1])
            pre_mixer = taps["pre_mixer"][:, -1:]
            mx.eval(logits, pre_mixer)
        return logits, pre_mixer

    def _mtp_keepalive(self, mcache, anchor: int, accepted_drafts: List[int], hidden_pre):
        """Step the MTP head over committed positions it did not draft
        (lookup/plain rounds), keeping its KV aligned 1:1."""
        if self.head is None:
            return
        h = hidden_pre
        _logits, h = self.head.step(anchor, h, mcache)
        for tok in accepted_drafts:
            _logits, h = self.head.step(tok, h, mcache)

    def generate(
        self,
        prompt_ids: List[int],
        max_tokens: int = 256,
        params: Optional[SamplingParams] = None,
        eos_ids: Optional[List[int]] = None,
        on_token=None,
    ) -> tuple[List[int], SpecStats]:
        params = params or SamplingParams()
        greedy = params.temperature == 0.0
        eos_ids = eos_ids if eos_ids is not None else [self.engine.cfg.eos_token_id]
        model = self.engine.model
        cache = self.engine.new_cache()
        stats = SpecStats()
        t_start = time.perf_counter()
        lookup = PromptLookup()

        logits, hidden_pre = self._prefill(cache, prompt_ids)
        mcache = (
            self.head.new_cache(base_position=len(prompt_ids))
            if self.head is not None
            else None
        )
        anchor = int(sample_token(logits, params, list(prompt_ids)).item())
        generated = [anchor]
        if on_token is not None:
            on_token(anchor)
        if anchor in eos_ids or max_tokens <= 1:
            stats.tokens = len(generated)
            stats.seconds = time.perf_counter() - t_start
            return generated, stats

        while len(generated) < max_tokens:
            context = prompt_ids + generated
            proposal = lookup.propose(context, self.max_lookup)
            prob = lookup.probability()
            window = WINDOWS[lookup.proposal_window] if lookup.proposal_window >= 0 else 0
            decision = self.controller.decide(
                self.max_mtp, len(proposal), prob, window
            )

            if decision.source == Source.MTP and decision.k > 0:
                k = decision.k
                entries_before = mcache["offset"]
                drafts: List[int] = []
                draft_logps = []
                h = hidden_pre
                tok = anchor
                for _ in range(k):
                    step_logits, h = self.head.step(tok, h, mcache)
                    mx.eval(step_logits)
                    if greedy:
                        tok = int(mx.argmax(step_logits, axis=-1).item())
                    else:
                        lp = mx.log_softmax(
                            step_logits.astype(mx.float32) / params.temperature, axis=-1
                        )
                        draft_logps.append(lp[0])
                        tok = int(mx.random.categorical(lp).item())
                    drafts.append(tok)
                t0 = time.perf_counter()
                if greedy:
                    committed, accepted, _l, taps = verify_round_greedy(
                        model, cache, anchor, drafts, capture_pre_mixer=True
                    )
                else:
                    committed, accepted, _l, taps = verify_round_sampled(
                        model, cache, anchor, drafts, mx.stack(draft_logps, axis=0),
                        temperature=params.temperature, capture_pre_mixer=True,
                    )
                self.controller.record_step(1 + k, time.perf_counter() - t0, 0.0)
                self.controller.record_mtp_outcome(k, accepted)
                stats.offered += k
                stats.accepted += accepted
                if accepted == k:
                    self.head.step(drafts[-1], h, mcache)
                self.head.trim_cache(mcache, entries_before + 1 + accepted)
                hidden_pre = taps["pre_mixer"][:, accepted : accepted + 1]

            elif decision.source == Source.LOOKUP and decision.k > 0:
                k = decision.k
                drafts = proposal[:k]
                t0 = time.perf_counter()
                if greedy:
                    committed, accepted, _l, taps = verify_round_greedy(
                        model, cache, anchor, drafts, capture_pre_mixer=True
                    )
                else:
                    vocab = self.engine.cfg.vocab_size
                    onehot = mx.arange(vocab)[None] == mx.array(drafts)[:, None]
                    rows = mx.where(onehot, 0.0, -1e30).astype(mx.float32)
                    committed, accepted, _l, taps = verify_round_sampled(
                        model, cache, anchor, drafts, rows,
                        temperature=params.temperature, capture_pre_mixer=True,
                    )
                self.controller.record_step(1 + k, time.perf_counter() - t0, 0.0)
                self.controller.record_lookup_outcome(window, k, accepted)
                stats.offered += k
                stats.accepted += accepted
                self._mtp_keepalive(mcache, anchor, drafts[:accepted], hidden_pre)
                hidden_pre = taps["pre_mixer"][:, accepted : accepted + 1]

            else:
                if self.head is not None:
                    self.head.step(anchor, hidden_pre, mcache)
                t0 = time.perf_counter()
                hidden, taps = model.forward(
                    mx.array([[anchor]], dtype=mx.int32), cache, capture_pre_mixer=True
                )
                step_logits = model.logits(hidden[:, -1])
                mx.eval(step_logits)
                self.controller.record_step(1, time.perf_counter() - t0, 0.0)
                self.controller.record_plain_round()
                hidden_pre = taps["pre_mixer"][:, -1:]
                committed = [
                    int(sample_token(step_logits, params, prompt_ids + generated).item())
                ]
                accepted = 0

            stats.rounds += 1
            lookup.observe(committed)
            stop = False
            for tok in committed:
                generated.append(tok)
                if on_token is not None:
                    on_token(tok)
                if tok in eos_ids or len(generated) >= max_tokens:
                    stop = True
                    break
            if stop:
                break
            anchor = committed[-1]
        stats.tokens = len(generated)
        stats.seconds = time.perf_counter() - t_start
        return generated, stats
