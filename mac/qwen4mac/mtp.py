"""Qwen4 native MTP head (the `-mtp` sibling checkpoint) + driver.

The head is a single full Qwen4 decoder layer (QSA attention + MoE) over
the hyper-connection stream, fed by fusing the next token's embedding
with the target's pre-mixer stream state:

    fused = fc_embedding(norm_e(embed(t)))  +  fc_hidden(norm_h(H))
    H'    = mtp_layer(fused)                       (one decoder layer)
    logits = target.lm_head(final_mixer(H'))

Chained autoregressively it drafts up to 3 tokens per round; the target
verifies them exactly (greedy or speculative sampling). All head weights
are BF16 as stored — nothing is quantized or stripped.

Ported from mlx-vlm 0.8.3's drafters/qwen4_exp_mtp.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import mlx.core as mx

from .attention import Attention, Rotary
from .config import TextConfig
from .dflash import SpecStats
from .generate import Engine, SamplingParams, sample_token
from .hyper import GatedResidual, inject
from .model import Qwen4Model
from .moe import MLP, SparseMoeBlock, SwitchGLU
from .norms import Qwen4RMSNorm
from .speculation import Mode, Source, SpeculationController
from .verify import verify_round_greedy, verify_round_sampled
from .weights import DenseLinear, DenseSwitchLinear

_PREFIXES = ("language_model.mtp.", "model.mtp.", "mtp.")


def _load_mtp_tree(folder: Path) -> dict:
    weights: dict = {}
    for shard in sorted(folder.glob("*.safetensors")):
        weights.update(mx.load(str(shard)))
    tree: dict = {}
    for key, value in weights.items():
        for prefix in _PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        tree[key] = value
    # Experts may be stored fused (gate_up) instead of switch_mlp layout.
    fused = "layers.0.mlp.experts.gate_up_proj"
    if fused in tree:
        gate_up = tree.pop(fused)
        inter = gate_up.shape[1] // 2
        tree["layers.0.mlp.switch_mlp.gate_proj.weight"] = gate_up[:, :inter]
        tree["layers.0.mlp.switch_mlp.up_proj.weight"] = gate_up[:, inter:]
    down = "layers.0.mlp.experts.down_proj"
    if down in tree:
        tree["layers.0.mlp.switch_mlp.down_proj.weight"] = tree.pop(down)
    # Stored keys may or may not carry the trailing ".weight".
    out: dict = {}
    for key, value in tree.items():
        out[key] = value
    return out


def _w(tree: dict, name: str) -> mx.array:
    if name in tree:
        return tree[name]
    if name + ".weight" in tree:
        return tree[name + ".weight"]
    raise KeyError(f"MTP tensor not found: {name} (have e.g. {sorted(tree)[:5]})")


def _dense(tree: dict, name: str) -> DenseLinear:
    return DenseLinear(_w(tree, name))


def _gr(cfg: TextConfig, tree: dict, prefix: str, use_combine: bool) -> GatedResidual:
    return GatedResidual.from_parts(
        hc_norm=Qwen4RMSNorm(
            _w(tree, prefix + ".hc_norm"), group_size=cfg.hidden_size, eps=cfg.rms_norm_eps
        ),
        down=_dense(tree, prefix + ".input_mix_weight_down"),
        up=_dense(tree, prefix + ".input_mix_weight_up"),
        inject_proj=_dense(tree, prefix + ".block_inject_weight") if use_combine else None,
        hc_count=cfg.hc_count,
        hidden_size=cfg.hidden_size,
    )


class _MTPLayer:
    def __init__(self, cfg: TextConfig, rotary: Rotary, tree: dict):
        prefix = "layers.0"
        self.attn_hyper = _gr(cfg, tree, prefix + ".attn_hyper_connection", True)
        self.mlp_hyper = _gr(cfg, tree, prefix + ".mlp_hyper_connection", True)
        self.attn = Attention.from_parts(
            cfg,
            rotary,
            tree,
            prefix + ".self_attn",
            q_proj=_dense(tree, prefix + ".self_attn.q_proj"),
            k_proj=_dense(tree, prefix + ".self_attn.k_proj"),
            v_proj=_dense(tree, prefix + ".self_attn.v_proj"),
            o_proj=_dense(tree, prefix + ".self_attn.o_proj"),
            index_proj=_dense(tree, prefix + ".self_attn.indexer.index_qk_proj"),
        )
        switch = SwitchGLU.from_parts(
            DenseSwitchLinear(_w(tree, prefix + ".mlp.switch_mlp.gate_proj")),
            DenseSwitchLinear(_w(tree, prefix + ".mlp.switch_mlp.up_proj")),
            DenseSwitchLinear(_w(tree, prefix + ".mlp.switch_mlp.down_proj")),
        )
        shared = MLP.from_parts(
            _dense(tree, prefix + ".mlp.shared_expert.gate_proj"),
            _dense(tree, prefix + ".mlp.shared_expert.up_proj"),
            _dense(tree, prefix + ".mlp.shared_expert.down_proj"),
        )
        self.mlp = SparseMoeBlock.from_parts(
            gate=_dense(tree, prefix + ".mlp.gate"),
            switch_mlp=switch,
            shared_expert=shared,
            shared_expert_gate=_dense(tree, prefix + ".mlp.shared_expert_gate"),
            top_k=cfg.num_experts_per_tok,
            norm_topk_prob=cfg.norm_topk_prob,
        )

    def __call__(self, hidden: mx.array, cache: dict, position_ids: mx.array) -> mx.array:
        mixed, hyper_input, iw = self.attn_hyper(hidden)
        branch = self.attn(mixed, cache, position_ids)
        hidden = inject(branch, hyper_input, iw)
        mixed, hyper_input, iw = self.mlp_hyper(hidden)
        branch = self.mlp(mixed)
        return inject(branch, hyper_input, iw)


class MTPHead:
    def __init__(self, folder: str | Path, target: Qwen4Model, cfg: TextConfig):
        tree = _load_mtp_tree(Path(folder))
        self.cfg = cfg
        self.target = target
        self.pre_fc_norm_embedding = Qwen4RMSNorm(
            _w(tree, "pre_fc_norm_embedding"), eps=cfg.rms_norm_eps
        )
        # One global RMS norm across all streams (per the reference).
        self.pre_fc_norm_hidden = Qwen4RMSNorm(
            _w(tree, "pre_fc_norm_hidden"), eps=cfg.rms_norm_eps
        )
        self.fc_embedding = _dense(tree, "fc_embedding")
        self.fc_hidden = _dense(tree, "fc_hidden")
        self.layer = _MTPLayer(cfg, target.rotary, tree)
        self.mixer = _gr(cfg, tree, "hyper_connection_mixer", False)

    def new_cache(self, base_position: int) -> dict:
        return {
            "k": None,
            "v": None,
            "index_keys": None,
            "index_pos": None,
            "offset": 0,
            "base": base_position,
        }

    @staticmethod
    def trim_cache(cache: dict, keep: int) -> None:
        if cache["k"] is not None:
            cache["k"] = cache["k"][:, :, :keep]
            cache["v"] = cache["v"][:, :, :keep]
        if cache["index_keys"] is not None:
            cache["index_keys"] = cache["index_keys"][:, :keep]
            cache["index_pos"] = cache["index_pos"][:keep]
        cache["offset"] = keep

    def step(self, token_id: int, hidden: mx.array, cache: dict):
        """One autoregressive MTP step.

        hidden: (1, 1, 4*hidden) pre-mixer stream state aligned with
        `token_id`'s position - 1 semantics of the reference: the state
        produced for the position BEFORE token_id's own layer pass.
        Returns (logits (1, vocab), new stream state (1, 1, 4*hidden)).
        """
        position = cache["base"] + cache["offset"]
        emb = self.target.embed_tokens(mx.array([[token_id]], dtype=mx.int32))
        projected_embedding = self.fc_embedding(self.pre_fc_norm_embedding(emb))
        streams = self.pre_fc_norm_hidden(hidden).reshape(
            1, 1, self.cfg.hc_count, self.cfg.hidden_size
        )
        projected_hidden = self.fc_hidden(streams)
        fused = (projected_embedding[:, :, None, :] + projected_hidden).reshape(
            1, 1, self.cfg.hc_count * self.cfg.hidden_size
        )
        out = self.layer(fused, cache, mx.array([position], dtype=mx.int32))
        mixed = self.mixer(out)
        return self.target.logits(mixed)[:, 0], out


class MTPGenerator:
    """Speculative generation with the MTP head under the cost-model
    controller (AUTO: MTP vs plain; lookup joins in P8)."""

    def __init__(self, engine: Engine, head: MTPHead, max_drafts: int = 3):
        self.engine = engine
        self.head = head
        self.max_drafts = max_drafts
        self.controller = SpeculationController(mode=Mode.AUTO, max_mtp=max_drafts, max_lookup=0)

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

        logits, hidden_pre = self._prefill(cache, prompt_ids)
        mcache = self.head.new_cache(base_position=len(prompt_ids))
        anchor = int(sample_token(logits, params, list(prompt_ids)).item())
        generated = [anchor]
        if on_token is not None:
            on_token(anchor)
        if anchor in eos_ids or max_tokens <= 1:
            stats.tokens = len(generated)
            stats.seconds = time.perf_counter() - t_start
            return generated, stats

        while len(generated) < max_tokens:
            decision = self.controller.decide(self.max_drafts, 0, 0.0)
            if decision.source != Source.MTP or decision.k == 0:
                # Plain step: run the anchor through the target. The MTP
                # layer still steps over the anchor (output discarded) so
                # its KV cache keeps exactly one entry per committed
                # position, in order.
                self.head.step(anchor, hidden_pre, mcache)
                t0 = time.perf_counter()
                hidden, taps = model.forward(
                    mx.array([[anchor]], dtype=mx.int32), cache, capture_pre_mixer=True
                )
                step_logits = model.logits(hidden[:, -1])
                mx.eval(step_logits)
                self.controller.record_step(1, time.perf_counter() - t0, 0.0)
                self.controller.record_plain_round()
                stats.rounds += 1
                hidden_pre = taps["pre_mixer"][:, -1:]
                nxt = int(sample_token(step_logits, params, prompt_ids + generated).item())
                generated.append(nxt)
                if on_token is not None:
                    on_token(nxt)
                if nxt in eos_ids:
                    break
                anchor = nxt
                continue

            k = decision.k
            entries_before = mcache["offset"]
            # Draft k tokens autoregressively (k MTP steps over the
            # anchor and the first k-1 drafts).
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
                    lp = mx.log_softmax(step_logits.astype(mx.float32) / params.temperature, axis=-1)
                    draft_logps.append(lp[0])
                    tok = int(mx.random.categorical(lp).item())
                drafts.append(tok)

            t0 = time.perf_counter()
            if greedy:
                committed, accepted, _logits, taps = verify_round_greedy(
                    model, cache, anchor, drafts, capture_pre_mixer=True
                )
            else:
                committed, accepted, _logits, taps = verify_round_sampled(
                    model,
                    cache,
                    anchor,
                    drafts,
                    mx.stack(draft_logps, axis=0),
                    temperature=params.temperature,
                    capture_pre_mixer=True,
                )
            dt = time.perf_counter() - t0
            self.controller.record_step(1 + k, dt, 0.0)
            self.controller.record_mtp_outcome(k, accepted)
            stats.rounds += 1
            stats.offered += k
            stats.accepted += accepted
            if accepted == k:
                # All drafts committed: the MTP layer has not yet
                # consumed the last draft's position. One catch-up step
                # (output discarded) keeps its KV aligned 1:1 with the
                # committed positions.
                self.head.step(drafts[-1], h, mcache)
            # MTP cache keeps the anchor step + accepted draft steps.
            self.head.trim_cache(mcache, entries_before + 1 + accepted)
            # Stream state at the last committed block position.
            hidden_pre = taps["pre_mixer"][:, accepted : accepted + 1]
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
