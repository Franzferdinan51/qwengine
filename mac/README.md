# qwengine — Mac port (branch `mac-port`)

A native Apple Silicon port of qwengine's design, in `mac/`:

- **Target**: Qwen4-35B-A3B MXFP4 (the fleet checkpoint
  `Duckets/Qwen4-35B-A3B-MLX-mxfp4`) on MLX — embedding, hyper-connection
  stream trunk (30 GatedDeltaNet + 10 QSA lightning-indexer attention
  layers), the PLE/ngram engram table (**never stripped**), MXFP4
  `mx.quantized_matmul` / `mx.gather_qmm` throughout, no final norm
  (the architecture has none).
- **Speculation**: qwengine's cost-model controller ported line-for-line
  (`qwen4mac/speculation.py`) choosing per round between the native MTP
  head (BF16 sibling checkpoint), the pristine RadixArk DFlash2 drafter,
  prompt lookup (a faithful port of qwengine's `text/prompt_lookup`),
  and plain decode. Verification is exact — greedy rounds reproduce
  plain greedy token-for-token; sampled rounds use speculative sampling.
- **Server**: OpenAI-compatible (`/v1/chat/completions`, streaming,
  reasoning split, tool-call surfacing, `timings` extension), stdlib only.

Layout:

```
mac/
  qwen4mac/   the engine (config, weights, model, gated_delta, attention,
              hyper, ple, moe, generate, verify, speculation, lookup,
              dflash, mtp, autogen, server, cli)
  bench/      the sustained-bench harness
  tests/      test_speculation.py (pure python), test_tiny_probes.py,
              parity_p1.py (vs mlx-vlm 0.8.3), gates.py (P2-P7 gates)
  STATUS.md   phase-by-phase build log with gate results and benches
```

Run:

```
~/.unsloth/studio/unsloth_studio/bin/python -m qwen4mac.cli generate "…"
~/.unsloth/studio/unsloth_studio/bin/python -m qwen4mac.cli --spec dflash bench --tokens 2000
~/.unsloth/studio/unsloth_studio/bin/python -m qwen4mac.cli --spec auto serve --port 8004
```
