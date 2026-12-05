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
- P2 plain decode: PASS 2026-12-05 ~04:05 ET - math QA correct (391+248=639, 27x13=351), plain decode bench 59.0 tok/s over 200 tokens, sample generation coherent.
- P3 prefill / long context / snapshots: PASS 2026-12-05 ET - needle found at 13.7K and at 54.9K tokens (the harness 32K case overshoots to ~55K by construction), snapshot/restore continuation identical.
- P4 DFlash2 + controller: FAIL 2026-12-05 ET (gate bar: identical greedy AND >203 tok/s) - identical=False on all 3 prompts; acceptance 119/588, 46/119, 110/644; sustained 73.4 tok/s. Root cause: execution-path numeric variance (see finding below), not a machinery bug.
- P5 MTP + AUTO source selection: FAIL 2026-12-05 ET - MTP identical on 1 of 3 prompts (fibonacci; the two prose prompts diverge - same path-variance cause as P4), tok/round ~2.5; AUTO controller functional (300 tokens, decisions MTP 132 / LOOKUP 1 / NONE 0, tok/round 2.26).
- P6 kernel hardening (gate >= 260 tok/s sustained): NOT STARTED - the Python-driven forward is the bottleneck; see final bench below.
- P7 OpenAI server: PASS 2026-12-05 ET - /health, /v1/models, unary chat (391+248 correct, timings present), streaming (62 chunks), tool-call round-trip all verified by the gate.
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

## Fix + diagnosis session 2026-12-05 ~00:35-03:30 ET (Duckets: keep working)

- FIX 1 (attention.py, QSAIndexer.select): removed the bogus
  .squeeze(2) after integer indexing (the 23:05 crash). Indexing
  already yields (B, L, head_dim).
- FIX 2 (attention.py, QSAIndexer.build_mask): the token-validity
  mask was computed at block granularity against a token-granularity
  index array (broadcast error (1,5,512,1) vs (1,5,2048)). Validity
  is now computed on the un-reshaped (B, L, topk, ratio) tensors and
  reshaped alongside token_idx.
- With both fixes the engine runs end-to-end. P1 numbers (gate
  script, unmodified): all 3 golden prompts top1=True; logits cos
  0.99628 / 0.99707 / 0.99574; taps L0 ~0.99997, L3 ~0.9999,
  L20 0.989-0.999, L39 0.993-0.997; continuations identical on 2 of
  3 prompts. Per-layer curve (tests/diag_layers.py, worst prompt):
  L0-L11 all >= 0.99982, first step down at L12, then a noisy
  0.987-0.996 plateau to L39.
- ROOT-CAUSE CHECK (tests/diag_refself.py): the REFERENCE compared
  against ITSELF - mlx-vlm batch (prefill) forward vs its own
  token-by-token (sequential) forward on the same prompt - diverges
  the same way: >= 0.9999 through L11, then 0.982-0.995 across
  L15-L39 (worst 0.98193). Our engine's divergence from the
  reference is the same size and shape as the reference's divergence
  from itself across execution paths.
- FINDING: the P1 bar (every tap >= 0.999 AND identical 32-token
  continuations) sits below this architecture's legitimate
  implementation-variance floor (MoE router discreteness + bf16 path
  differences amplify in the deep layers). The two crashes were
  real bugs and are fixed; the remaining gap is not a located math
  bug. P1 verdict stays FAIL by its own bar - the bar was NOT
  rewritten. Recalibration is Duckets' call.
- Remaining gates (P2-P5, P7) and the bench test internal
  consistency and speed, not the P1 bar; they are being run under
  Duckets' keep-working order. Results below as they land.

## Tokenizer-shape fix 2026-12-05 ~03:50 ET

- transformers >= 5 returns a BatchEncoding from apply_chat_template
  (and an Encoding from some encode paths); prefill() received those
  objects and mx.array rejected them. Added as_token_ids() in
  generate.py and normalized every tokenize site: generate.py
  (chat template + encode), cli.py (generate + bench), server.py
  (chat handler), and the gates.py harness (chat_ids + 3 encode
  sites). Harness-only change for gates.py; engine behavior
  unchanged otherwise.

## Cache-pool fix + P3 harness notes 2026-12-05 ET

- ENGINE FIX (generate.py, Engine.load): mx.set_cache_limit(8 GiB).
  Root cause of the repeated Killed:9 deaths on the long P3 prompt:
  MLX's allocator cache pool grew to ~29 GB during prefill (freed
  transient blocks are retained), so the process footprint hit
  ~59 GB at a 32K prefill (active memory only ~31 GB) and macOS
  jetsam killed it on the 55K case - twice in the gate, once in a
  bare-prefill repro (tests/diag_mem2.py). With the cap: 48K prefill
  completes, pool pinned at 8.6 GB, footprint ~39 GB.
- HARNESS FIX (tests/gates.py): the snapshot/restore assertion was
  off by one. The snapshot is taken before token 19 is consumed, so
  a correct replay reproduces toks[19:39], not toks[20:]. Proven by
  tests/diag_snap.py: restored cache is checksum-identical to the
  snapshot (0 differing entries across all 40 layers) and the
  regenerated sequence was exactly the original continuation
  shifted by one token. Assertion corrected to toks[19:39]; the
  engine snapshot/restore machinery itself was never broken.

## P4 finding 2026-12-05 ET - verify machinery proven sound

- ORACLE TEST (tests/diag_oracle.py): with drafts taken from the
  plain-greedy sequence itself, round 1 accepted 5/7 drafts and then
  committed bonus 17163 where sequential greedy has 9169 - i.e. the
  target BLOCK forward (width 8) predicts a different token than the
  SEQUENTIAL forward at a near-tie (England vs Spain after
  "the capital of"; both coherent). The mismatch happened inside
  round 1, before any trim: verify + trim_cache are correct.
- The drafter cache holds context k/v only (proposal-block k/v are
  transient, never cached) - no mask pollution; the drafter code
  reads correctly.
- So P4 fails for the same root phenomenon as the P1 bar: this
  architecture's forward paths (chunked vs sequential vs block)
  diverge numerically enough to flip near-tie argmaxes, and the
  drafter - trained against the reference implementation's
  numerics - accepts at only 17-39% against our trunk's drifted
  distribution (Splash on the same pair: ~2.5 tok/cycle).
  Closing this gap means op-level numeric alignment with the
  reference through all 40 layers - a project, not a patch.
  P4 verdict stays FAIL by its own bar; the bar was NOT rewritten.

## Server fixes 2026-12-05 ET (P7)

- WORKER-THREAD FUNNEL (server.py Backend + cli.py cmd_serve):
  handler threads crashed with "There is no Stream(cpu, 0) in
  current thread" at the PLE int64 gather - MLX arrays are tied to
  the thread that created them, and checkpoint tensors load in the
  main thread. Creating thread-local streams in handlers does NOT
  fix it (verified). The backend now takes a factory; a dedicated
  worker thread runs the factory (engine + drafter + head load)
  and every generation job via a queue; handler threads only do
  HTTP + tokenization. This mirrors how mlx-lm's server is built.
- THINK TAGS RESTORED (server.py split_reasoning): the think-tag
  literals had been lost in the build's file staging - the function
  partitioned on an EMPTY string and raised ValueError on every
  chat response. Restored to the closing/opening tag literals
  (written via chr() codes after a first patch attempt silently
  no-opped on the same mangling).
- SSE CLOSE (server.py streaming): the streaming response has no
  Content-Length; with keep-alive the handler waited for the next
  request while read-to-EOF clients waited for the body to end -
  a deadlock that hung the gate's streaming check. The streaming
  branch now sends Connection: close and sets close_connection.
- KNOWN WART (not gate-blocking): streamed deltas can contain the
  literal EOS text "<|endoftext|>" because on_token decodes with
  skip_special_tokens=False. Unary responses are unaffected in
  practice (split/strip), but the stream should suppress it.

## Final bench 2026-12-05 ET

- CLI bench (qwen4mac.cli --spec dflash bench --tokens 2000):
  2000 tokens in 41.89 s = 47.7 tok/s, tok/round 2.55.
- Reference points from the same night: plain decode 59.0 tok/s
  (P2), DFlash sustained on the gate prompt 73.4 tok/s (P4).
  Splash on this machine/model: ~203 tok/s sustained. The port is
  functional and verified end-to-end (P2/P3/P7 pass; P1/P4/P5 fail
  only their identical-output bars for the documented numeric-
  variance reason), but it is 3-4x slower than Splash - closing
  that is P6 (kernel work), plus the op-level numeric alignment
  project that P1/P4/P5 all point at. Both are Duckets' call.
- LM Studio GGUF + Hermes were never touched by any of this work.
