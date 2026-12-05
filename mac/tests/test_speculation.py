"""Pure-Python tests for the speculation controller and prompt lookup.

No MLX required:  python3 -m pytest tests/test_speculation.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qwen4mac.lookup import PromptLookup
from qwen4mac.speculation import Mode, Source, SpeculationController


def test_dflash_mode_always_full_block():
    c = SpeculationController(mode=Mode.DFLASH, max_mtp=7)
    d = c.decide(7, 0, 0.0)
    assert d.source == Source.MTP and d.k == 7
    d = c.decide(0, 0, 0.0)
    assert d.source == Source.NONE and d.k == 0


def test_auto_prefers_mtp_with_good_acceptance():
    c = SpeculationController(mode=Mode.AUTO, max_mtp=3, max_lookup=7)
    d = c.decide(3, 0, 0.0)
    assert d.source == Source.MTP and d.k == 3
    for _ in range(30):
        c.record_step(1 + d.k, 0.006, 0.0)
        c.record_mtp_outcome(d.k, d.k)
        d = c.decide(3, 0, 0.0)
    assert c.stats[Source.MTP].acceptance == 1.0
    assert c.tokens_per_round() > 3.5


def test_bad_acceptance_falls_back_to_plain():
    c = SpeculationController(mode=Mode.AUTO, max_mtp=3, max_lookup=0)
    for _ in range(60):
        c.record_step(4, 0.006, 0.0)
        c.record_mtp_outcome(3, 0)
    d = c.decide(3, 0, 0.0)
    assert d.source == Source.NONE or d.k <= 1


def test_record_step_learns_base_latency():
    c = SpeculationController(mode=Mode.AUTO)
    c.record_step(1, 0.010, 0.0)
    assert abs(c.step_latency(1) - 0.010) < 0.004


def test_lookup_proposes_repeated_continuation():
    lk = PromptLookup()
    text = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8]
    prop = lk.propose(text, 4)
    assert prop[:2] == [9, 10]
    assert 0.0 < lk.probability() <= 0.97


def test_lookup_observe_raises_estimate():
    lk = PromptLookup()
    base = [5, 6, 7, 8, 9, 10, 11, 12]
    text = base + [42] + base
    prop = lk.propose(text, 3)
    assert prop and prop[0] == 42
    p0 = lk.probability()
    lk.observe([42, 5, 6])
    prop = lk.propose(text + [42], 3)
    assert lk.probability() >= p0


def test_lookup_no_repeat_no_proposal():
    lk = PromptLookup()
    assert lk.propose([1, 2, 3, 4, 5], 4) == []
    assert lk.probability() == 0.0
