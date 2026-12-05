# Mac port — STATUS

Build log for the qwengine Mac port (Duckets' order 2026-12-04 19:55 ET:
"do it all push to github and test it"). Phases per PORT-PLAN.md.
Honest numbers only; a failed gate is recorded as failed.

## Setup / incidents

- Repo: ~/qwengine-mac on the Mac Studio, branch `mac-port` (base 29f025d).
- Python: Studio venv (~/.unsloth/studio/unsloth_studio/bin/python, mlx 0.32.5)
  for the engine; ~/qwengine-mac/.venv with mlx-vlm==0.8.3 as the P1
  parity reference only.
- INCIDENT 2026-12-04 ~20:2x: the VM's /tmp (tmpfs) reset mid-build and
  wiped the staging tree + reference sources. Everything was rebuilt
  from the session record into ~/workspace/qwengine-staging (durable)
  before being copied here. No Mac-side state was affected.
- Verified pre-Mac: all modules py_compile clean; the speculation
  controller + prompt lookup smoke-tested on the VM (pure Python):
  DFlash mode decides full width; AUTO learns (tokens/round 3.98 at
  full acceptance after 50 rounds); lookup proposes [9, 10] for a
  repeated 8-token window with prior probability 0.25 (matches the
  C++ Beta prior (1)/(1+3)).

## Assets (P0, verified)

- Checkpoint: /Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4
  (2,449 tensors, MXFP4; PLE table MXFP4 ~10.88 GB at layers.1.ple — kept whole)
- Drafter (pristine only): /Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-Dflash2
- MTP sibling (BF16, 32 tensors): /Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-MLX-mxfp4-mtp

## Phases

- P0 recon: DONE (see ../P0-REPORT.md in the parent workspace notes).
- Pre-gate verification (2026-12-04 ~20:25 ET):
  - Checkpoint config.json read on the Mac: my load_text_config
    reproduces every P0 value exactly (layer_types spelled
    linear_attention/full_attention in a 3:1 pattern, flat indexer_*
    keys 4 heads / 128 dim / budget 2048 / ratio 4, rotary_dim 64,
    hc 4/256, ple_layer_ids [2], eos 248044). norm_topk_prob is absent
    from the config; the reference default (True) is used.
  - Drafter tensor inventory (81) matches dflash.py's expectations
    exactly, incl. codebook keys stored without ".weight" (sanitize
    adds it). MTP sibling inventory (32) matches mtp.py (switch_mlp
    layout already, all keys ".weight"-suffixed).
  - Tiny probes PASS (tests/test_tiny_probes.py, Studio python):
    mx.gather_qmm with the SwitchGLU expansion returns (B, L, k, 1, out)
    and matches manual dequantize+matmul to 0.058 max abs err;
    mx.quantized_matmul matches to 0.059 (bf16 rounding level).
  - Dry load PASS: Qwen4Model + DFlash2Drafter + MTPHead all construct
    against the real checkpoint trees with zero missing keys (lazy
    mx.load, no eval). Reference API for parity confirmed from the
    installed mlx-vlm 0.8.3 sources (LanguageModel.model trunk,
    make_cache, hidden_sink capture semantics identical to ours;
    norm_topk_prob default True matches; GDN q/k L2-norm form matches).
  - GDN differential PASS: gated_delta_chunked == gated_delta_ops to
    ~1e-4 max abs err at T = 1/5/64/130 (multi-chunk included).
  - RAM GATE: at 20:21 ET the Mac had 13 GB free (GGUF GENERATING for
    Hermes + full working set) — under the ~40 GB threshold, so no
    test loads yet. P1+ gate runs wait for headroom; code-only work
    continues meanwhile.
  - RAM WATCH 20:30–20:53 ET (8 checks, ~3 min apart): free RAM stayed
    6–11 GB the whole window (wired grew 38G -> 46G; the Hermes GGUF
    session is still GENERATING). No test load was attempted — the
    ~40 GB rule held. ALL phase gates (P1 parity, P2–P7, the final
    2,000-token bench) are CODE-COMPLETE and blocked only on this
    headroom. Next attempt: re-check `lms ps` + PhysMem; when free
    RAM >= ~40 GB, run in order:
      .venv/bin/python mac/tests/parity_p1.py        (P1)
      Studio python mac/tests/gates.py p2|p3|p4|p5|p7
      Studio python -m qwen4mac.cli --spec dflash bench --tokens 2000
    (run from ~/qwengine-mac/mac; commit + push after each gate.)
- P1 load + parity vs mlx-vlm 0.8.3 qwen4_moe: FAILED 2026-12-04 ~23:05 ET (gate run, see below) — engine forward crashes in the QSA indexer before any parity numbers are produced. P2-P5, P7 and the final bench were NOT run (decisive-failure rule).
- P2 plain decode: PENDING (code written)
- P3 prefill / long context / snapshots: PENDING (code written)
- P4 DFlash2 + controller: PENDING (code written)
- P5 MTP + AUTO source selection: PENDING (code written)
- P6 kernel hardening (gate >= 260 tok/s sustained): PENDING
- P7 OpenAI server: PENDING (code written)
- P8 stretch (prompt lookup in AUTO, prefix snapshots): lookup WIRED
  into autogen.py; prefix-cache snapshots NOT built (engine snapshot/
  restore primitives exist in model.py)

## Machine discipline

- The LM Studio GGUF (Hermes' live work) is never unloaded; no LM
  Studio / Hermes process is ever killed. Test loads only when free
  RAM >= ~40 GB (checked via lms ps + top PhysMem before every load).
- Only this build's own test processes are killed, by exact pid.

## Gate run 2026-12-04 ~22:58-23:05 ET (overnight gate-runner)

- Headroom at run start: PhysMem 87G used / 40G unused — met the ~40 GB
  threshold for the first time (Hermes GGUF session IDLE, not generating).
  The Qwen4 GGUF in LM Studio was never touched and was verified still
  loaded + IDLE after the run.
- Harness fixes (test script only, engine untouched): parity_p1.py used
  the mlx-vlm 0.8.3 `load_model` API incorrectly — it returns the model
  alone and expects a Path. The script now uses `mlx_vlm.utils.load()`,
  which returns (model, processor). With that, the REFERENCE forward ran
  clean for all three golden prompts.
- P1 RESULT: FAIL — decisive engine failure. Our forward crashes on the
  first full-attention layer:
    File "qwen4mac/model.py", line 250, in forward
    File "qwen4mac/model.py", line 149, in __call__
    File "qwen4mac/attention.py", line 193, in __call__
      selection = self.indexer.select(x, cache, position_ids)
    File "qwen4mac/attention.py", line 76, in select
      raw_keys = qk[:, :, self.n_heads].squeeze(2)
  ValueError: [squeeze] Cannot squeeze axis 2 with size 128 which is not equal to 1.
  Root cause (read from the code): qk is reshaped to
  (B, L, n_heads + 1, head_dim) with head_dim=128; integer-indexing
  qk[:, :, n_heads] already yields (B, L, head_dim), so the extra
  .squeeze(2) tries to squeeze the 128-wide head_dim axis and always
  raises. The full-attention forward path therefore never executed in
  pre-gate verification (dry load only). Full traceback: mac/p1.log
  (local run log, not committed).
- Disposition per the gate-runner rules: a real engine logic failure is
  decisive — remaining gates + bench not attempted, this gate job is
  disabled, and the failure is reported. The engine was NOT patched by
  the gate-runner; fixing attention.py is a build decision for Duckets.
