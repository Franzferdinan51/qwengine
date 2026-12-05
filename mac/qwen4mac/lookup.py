"""Prompt lookup — a faithful Python port of qwengine's
text/prompt_lookup.{h,cpp}.

Proposals continue the context with the tokens that followed the most
recent earlier occurrence of its longest indexed suffix window (8, 4, 2
tokens). Each window keeps a Beta-style estimate (hits/misses with 0.9
decay, priors 1/3, clamped to [0.01, 0.97]); a suffix matching its
earlier occurrence beyond the longest window adds prior hits, so copied
text is trusted quickly.
"""

from __future__ import annotations

import math
from typing import List, Optional

WINDOWS = [8, 4, 2]
DECAY = 0.9
PRIOR_HITS = 1.0
PRIOR_MISSES = 3.0
MINIMUM = 0.01
MAXIMUM = 0.97
MATCH_FLOOR = 8
MATCH_LIMIT = 128
MATCH_WEIGHT = 1.0
CONFIDENT = 0.96

_MASK64 = (1 << 64) - 1


def _window_hash(tokens: List[int], start: int, length: int) -> int:
    h = (0x9E3779B97F4A7C15 ^ length) & _MASK64
    for i in range(start, start + length):
        h ^= tokens[i] & 0xFFFFFFFF
        h = (h * 0xFF51AFD7ED558CCD) & _MASK64
        h ^= h >> 32
    return h


class _WindowTable:
    """Open-addressed map: window hash -> latest end position (+1; 0 = empty)."""

    def __init__(self):
        self.keys: List[int] = []
        self.ends: List[int] = []
        self.size = 0

    def insert(self, key: int, end: int) -> None:
        if (self.size + 1) * 2 > len(self.keys):
            old_keys, old_ends = self.keys, self.ends
            capacity = max(4096, len(old_keys) * 2)
            self.keys = [0] * capacity
            self.ends = [0] * capacity
            self.size = 0
            for slot in range(len(old_keys)):
                if old_ends[slot] != 0:
                    self.insert(old_keys[slot], old_ends[slot] - 1)
        mask = len(self.keys) - 1
        slot = key & mask
        while True:
            if self.ends[slot] == 0:
                self.keys[slot] = key
                self.ends[slot] = end + 1
                self.size += 1
                return
            if self.keys[slot] == key:
                self.ends[slot] = end + 1
                return
            slot = (slot + 1) & mask

    def find(self, key: int) -> int:
        if not self.keys:
            return 0
        mask = len(self.keys) - 1
        slot = key & mask
        while True:
            if self.ends[slot] == 0:
                return 0
            if self.keys[slot] == key:
                return self.ends[slot]
            slot = (slot + 1) & mask

    def clear(self) -> None:
        self.keys = [0] * len(self.keys)
        self.ends = [0] * len(self.ends)
        self.size = 0


class PromptLookup:
    def __init__(self):
        self.tables = [_WindowTable() for _ in WINDOWS]
        self.estimates = [[0.0, 0.0] for _ in WINDOWS]  # [hits, misses]
        self.indexed = 0
        self.indexed_last = 0
        self.proposal: List[int] = []
        self.proposal_window = -1
        self.proposal_match = 0

    def _index_until(self, context: List[int], end: int) -> None:
        for position in range(self.indexed, end):
            for w, length in enumerate(WINDOWS):
                if position + 1 < length:
                    continue
                self.tables[w].insert(
                    _window_hash(context, position + 1 - length, length), position
                )
        if end > self.indexed:
            self.indexed = end
            self.indexed_last = context[end - 1]

    def propose(self, context: List[int], max_out: int) -> List[int]:
        self.proposal = []
        self.proposal_window = -1
        length = len(context)
        if self.indexed > length or (
            self.indexed != 0 and context[self.indexed - 1] != self.indexed_last
        ):
            for table in self.tables:
                table.clear()
            self.estimates = [[0.0, 0.0] for _ in WINDOWS]
            self.indexed = 0
        if length < 2 or max_out <= 0:
            return []
        self._index_until(context, length - 1)
        for w, size in enumerate(WINDOWS):
            if length < size + 1:
                continue
            suffix_start = length - size
            end1 = self.tables[w].find(_window_hash(context, suffix_start, size))
            if end1 == 0:
                continue
            end = end1 - 1
            if context[end + 1 - size : end + 1] != context[suffix_start:]:
                continue
            match = size
            while (
                match < MATCH_LIMIT
                and match <= end
                and context[end - match] == context[length - 1 - match]
            ):
                match += 1
            period = length - 1 - end
            out: List[int] = []
            for j in range(max_out):
                source = end + 1 + j
                out.append(context[source] if source < length else out[j - period])
            self.proposal = out
            self.proposal_window = w
            self.proposal_match = match
            return list(out)
        return []

    def observe(self, committed: List[int]) -> Optional[int]:
        """Score the last proposal; returns the window used (or None)."""
        if self.proposal_window < 0:
            return None
        limit = min(len(self.proposal), len(committed))
        hits = 0
        while hits < limit and self.proposal[hits] == committed[hits]:
            hits += 1
        est = self.estimates[self.proposal_window]
        est[0] = DECAY * est[0] + hits
        est[1] = DECAY * est[1] + (1.0 if hits < limit else 0.0)
        window = WINDOWS[self.proposal_window]
        self.proposal_window = -1
        return window

    def last_accepted(self, committed: List[int]) -> int:
        limit = min(len(self.proposal), len(committed))
        hits = 0
        while hits < limit and self.proposal[hits] == committed[hits]:
            hits += 1
        return hits

    def log_probability(self) -> float:
        if self.proposal_window < 0:
            return 0.0
        hits, misses = self.estimates[self.proposal_window]
        matched = MATCH_WEIGHT * max(0, self.proposal_match - MATCH_FLOOR)
        probability = (hits + PRIOR_HITS + matched) / (
            hits + misses + PRIOR_HITS + PRIOR_MISSES + matched
        )
        return math.log(min(MAXIMUM, max(MINIMUM, probability)))

    def probability(self) -> float:
        if self.proposal_window < 0:
            return 0.0
        return math.exp(self.log_probability())

    def confident(self) -> bool:
        return self.proposal_window >= 0 and self.log_probability() >= math.log(CONFIDENT)
