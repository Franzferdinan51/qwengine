"""Speculation controller — a faithful Python port of qwengine's
engine/speculation.{h,cpp} (read line-by-line from the upstream source;
the learning rules, probe schedule, and acceptance bookkeeping match
the C++ exactly).

value(source, k) = (1 + sum_i prod_j a_j) / L(1 + k),
L(T) = D * (1 + gamma*T) + c * kappa * T.

Mac retune: only the latency priors differ — qwengine's D=3.5 ms is an
RTX 5090 number; this port defaults D to 5.5 ms (plain MXFP4 step on
M5 Max). gamma starts at 0.06, c and kappa at 0, as upstream. The
controller learns everything else online, exactly as upstream.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List


class Mode(Enum):
    AUTO = "auto"
    MTP = "mtp"
    DFLASH = "dflash"
    LOOKUP = "lookup"
    NONE = "none"


class Source(Enum):
    NONE = 0
    MTP = 1
    LOOKUP = 2


MAX_WIDTH = 8
MAX_MTP_DRAFTS = 3
MAX_DFLASH_DRAFTS = 7
MAX_MODEL_DRAFTS = 7
MAX_LOOKUP_DRAFTS = 7
LOOKUP_WINDOWS = [8, 4, 2]
MTP_ACCEPTANCE = [0.70, 0.65, 0.65, 0.60, 0.55, 0.50, 0.45]
DFLASH_ACCEPTANCE = [0.85, 0.80, 0.78, 0.75, 0.72, 0.70, 0.68]
START_WEIGHT = 10.0
MAX_WEIGHT = 50.0
MIN_WEIGHT = 5.0
WEIGHT_DECAY = 0.99
LOOKUP_ALPHA = 0.05
BASE_ALPHA = 0.2
CPU_TOKEN_ALPHA = 0.05
TOKEN_SHARE_RATE = 0.08
CPU_DELAY_RATE = 0.03
MIN_TOKEN_SHARE, MAX_TOKEN_SHARE = 0.01, 0.5
MAX_CPU_DELAY = 1.5
PROBE_INTERVAL = 32
MAX_PROBE_INTERVAL = 128
PROBE_BUDGET = 0.004


@dataclass
class SourceStats:
    decisions: int = 0
    rounds: int = 0
    drafts_offered: int = 0
    drafts_accepted: int = 0

    @property
    def tokens_per_round(self) -> float:
        return (self.drafts_accepted + self.rounds) / self.rounds if self.rounds else 0.0

    @property
    def acceptance(self) -> float:
        return self.drafts_accepted / self.drafts_offered if self.drafts_offered else 0.0


@dataclass
class Decision:
    source: Source
    k: int  # drafts to verify; step width T = 1 + k
    value: float = 0.0  # expected committed tokens per second
    probe: bool = False

    @property
    def width(self) -> int:
        return 1 + self.k


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class SpeculationController:
    def __init__(
        self,
        mode: Mode = Mode.AUTO,
        max_mtp: int = MAX_MTP_DRAFTS,
        max_lookup: int = MAX_LOOKUP_DRAFTS,
        base_seconds: float = 0.0055,  # Mac prior (upstream: 0.0035)
        token_share: float = 0.06,
    ):
        self.mode = mode
        self.max_mtp = _clamp(max_mtp, 0, MAX_MODEL_DRAFTS)
        self.max_lookup = _clamp(max_lookup, 0, MAX_LOOKUP_DRAFTS)
        self.base = base_seconds
        self.token_share = token_share
        self.cpu_delay = 0.0
        self.cpu_token = 0.0
        self.recent_width = 1.0
        self.recent_cpu = 0.0
        self.measured_any = False
        self.measured = [0] * MAX_WIDTH
        self.mtp_accept = list(
            DFLASH_ACCEPTANCE
            if (mode == Mode.DFLASH or self.max_mtp > MAX_MTP_DRAFTS)
            else MTP_ACCEPTANCE
        )
        self.mtp_weight = [START_WEIGHT] * MAX_MODEL_DRAFTS
        self.lookup_accept = [0.8, 0.8, 0.8]
        self.stats: Dict[Source, SourceStats] = {s: SourceStats() for s in Source}
        self.since_probe = 0
        self.probe_wider = False
        self.probes = 0

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def window_index(window: int) -> int:
        for i, w in enumerate(LOOKUP_WINDOWS):
            if w == window:
                return i
        return -1

    def lookup_acceptance(self, window: int) -> float:
        i = self.window_index(window)
        return self.lookup_accept[i] if i >= 0 else min(self.lookup_accept)

    def lookup_prob(self, token_prob: float, window: int) -> float:
        if token_prob == token_prob and 0.0 < token_prob <= 1.0:  # NaN check
            return token_prob
        return self.lookup_acceptance(window)

    def step_latency(self, T: int) -> float:
        t = float(_clamp(T, 1, MAX_WIDTH))
        return self.base * (1.0 + self.token_share * t) + self.cpu_delay * self.cpu_token * t

    def expected_tokens(self, source: Source, k: int, p: float) -> float:
        tokens, run = 1.0, 1.0
        if source == Source.MTP:
            for i in range(_clamp(k, 0, self.max_mtp)):
                run *= self.mtp_accept[i]
                tokens += run
        elif source == Source.LOOKUP:
            for _ in range(_clamp(k, 0, MAX_LOOKUP_DRAFTS)):
                run *= p
                tokens += run
        return tokens

    def expected_value(self, source: Source, k: int, lookup_token_prob: float = 0.0) -> float:
        if source == Source.MTP:
            k = _clamp(k, 0, self.max_mtp)
        elif source == Source.LOOKUP:
            k = _clamp(k, 0, MAX_LOOKUP_DRAFTS)
        else:
            k = 0
        p = self.lookup_prob(lookup_token_prob, 0)
        return self.expected_tokens(source, k, p) / self.step_latency(1 + k)

    # -- decision ----------------------------------------------------------
    def decide(
        self,
        mtp_drafts_available: int,
        lookup_drafts_available: int,
        lookup_token_prob: float,
        lookup_window: int = 0,
    ) -> Decision:
        use_mtp = self.mode in (Mode.AUTO, Mode.MTP, Mode.DFLASH)
        use_lookup = self.mode in (Mode.AUTO, Mode.LOOKUP)
        kmtp = _clamp(mtp_drafts_available, 0, self.max_mtp) if use_mtp else 0
        klook = _clamp(lookup_drafts_available, 0, self.max_lookup) if use_lookup else 0
        p = self.lookup_prob(lookup_token_prob, lookup_window)

        def value(source: Source, k: int) -> float:
            return self.expected_tokens(source, k, p) / self.step_latency(1 + k)

        if self.mode == Mode.DFLASH:
            d = Decision(
                Source.MTP if kmtp > 0 else Source.NONE,
                kmtp,
                value(Source.MTP, kmtp) if kmtp > 0 else 1.0 / self.step_latency(1),
            )
            self.stats[d.source].decisions += 1
            return d

        best = Decision(Source.NONE, 0, 1.0 / self.step_latency(1))
        dflash_mode = self.max_mtp > MAX_MTP_DRAFTS
        for k in range(1, max(kmtp, klook) + 1):
            if k <= kmtp and (not dflash_mode or k == kmtp):
                v = value(Source.MTP, k)
                if v > best.value * (1.0 + 1e-9):
                    best = Decision(Source.MTP, k, v)
            if k <= klook:
                v = value(Source.LOOKUP, k)
                if v > best.value * (1.0 + 1e-9):
                    best = Decision(Source.LOOKUP, k, v)
        if not dflash_mode and (kmtp > 0 or klook > 0):
            self.since_probe += 1
            if self.since_probe >= PROBE_INTERVAL:
                source = (
                    best.source
                    if best.source != Source.NONE
                    else (Source.MTP if kmtp > 0 else Source.LOOKUP)
                )
                available = kmtp if source == Source.MTP else klook
                wider = best.k + 1 if best.k + 1 <= available else 0
                narrower = best.k - 1 if best.k - 1 >= 1 else 0
                k = (wider or narrower) if self.probe_wider else (narrower or wider)
                if k > 0:
                    probe_value = value(source, k)
                    lost_rounds = (
                        max(0.0, best.value - probe_value)
                        * self.step_latency(1 + k)
                        / (best.value * self.step_latency(1 + best.k))
                    )
                    interval = min(float(MAX_PROBE_INTERVAL), lost_rounds / PROBE_BUDGET)
                    if self.since_probe >= interval:
                        self.probe_wider = k < best.k
                        best = Decision(source, k, probe_value, probe=True)
                        self.since_probe = 0
                        self.probes += 1
        self.stats[best.source].decisions += 1
        return best

    # -- learning ----------------------------------------------------------
    def record_step(self, T: int, seconds: float, cpu_seconds: float) -> None:
        if T < 1 or T > MAX_WIDTH or not (seconds > 0.0) or not math.isfinite(seconds):
            return
        if not (cpu_seconds >= 0.0) or not math.isfinite(cpu_seconds):
            cpu_seconds = 0.0
        self.measured[T - 1] += 1
        t = float(T)
        if not self.measured_any:
            self.base = max(0.1 * seconds, seconds - self.cpu_delay * cpu_seconds) / (
                1.0 + self.token_share * t
            )
            self.cpu_token = cpu_seconds / t
            self.recent_width = t
            self.recent_cpu = cpu_seconds
            self.measured_any = True
            return
        error = seconds - (self.base * (1.0 + self.token_share * t) + self.cpu_delay * cpu_seconds)
        dc = cpu_seconds - self.recent_cpu
        dt = t - self.recent_width
        c_floor = 0.05 * self.base
        self.cpu_delay = _clamp(
            self.cpu_delay + CPU_DELAY_RATE * error * dc / (dc * dc + c_floor * c_floor),
            0.0,
            MAX_CPU_DELAY,
        )
        if abs(dt) >= 0.5:
            self.token_share = _clamp(
                self.token_share
                + TOKEN_SHARE_RATE * error * dt / (self.base * (dt * dt + 0.25)),
                MIN_TOKEN_SHARE,
                MAX_TOKEN_SHARE,
            )
        self.base = max(1e-6, self.base + BASE_ALPHA * error / (1.0 + self.token_share * t))
        self.cpu_token += CPU_TOKEN_ALPHA * (cpu_seconds / t - self.cpu_token)
        self.recent_width += BASE_ALPHA * (t - self.recent_width)
        self.recent_cpu += BASE_ALPHA * (cpu_seconds - self.recent_cpu)

    def _age_mtp(self, offered: int) -> None:
        for i in range(max(offered, 0), self.max_mtp):
            self.mtp_weight[i] = max(MIN_WEIGHT, self.mtp_weight[i] * WEIGHT_DECAY)

    def record_mtp_outcome(self, offered: int, accepted: int) -> None:
        if offered <= 0:
            return
        accepted = _clamp(accepted, 0, offered)
        observed = min(offered, accepted + 1, self.max_mtp)
        for i in range(observed):
            self.mtp_weight[i] = min(MAX_WEIGHT, self.mtp_weight[i] + 1.0)
            target = 1.0 if i < accepted else 0.0
            self.mtp_accept[i] += (target - self.mtp_accept[i]) / self.mtp_weight[i]
        self._age_mtp(offered)
        st = self.stats[Source.MTP]
        st.rounds += 1
        st.drafts_offered += offered
        st.drafts_accepted += accepted

    def record_lookup_outcome(self, window: int, offered: int, accepted: int) -> None:
        if offered <= 0:
            return
        accepted = _clamp(accepted, 0, offered)
        w = self.window_index(window)
        if w >= 0:
            a = self.lookup_accept[w]
            for i in range(1, min(offered, accepted + 1) + 1):
                a += LOOKUP_ALPHA * ((1.0 if i <= accepted else 0.0) - a)
            self.lookup_accept[w] = a
        st = self.stats[Source.LOOKUP]
        st.rounds += 1
        st.drafts_offered += offered
        st.drafts_accepted += accepted

    def record_plain_round(self) -> None:
        self._age_mtp(0)
        self.stats[Source.NONE].rounds += 1

    def tokens_per_round(self) -> float:
        rounds = sum(s.rounds for s in self.stats.values())
        tokens = sum(s.rounds + s.drafts_accepted for s in self.stats.values())
        return tokens / rounds if rounds else 0.0
