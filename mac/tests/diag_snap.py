import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'

from qwen4mac.generate import Engine, SamplingParams, sample_token, as_token_ids
from qwen4mac.model import Qwen4Model

engine = Engine(MODEL)
engine.load()
ids = as_token_ids(engine.tokenizer.apply_chat_template(
    [{"role": "user", "content": "Count from 1 to 50, comma separated."}],
    add_generation_prompt=True, tokenize=True))
params = SamplingParams()

def describe(cache):
    out = {}
    for i, e in enumerate(cache["layers"]):
        d = {}
        for k, v in e.items():
            if isinstance(v, mx.array):
                d[k] = (tuple(v.shape), float(mx.sum(v.astype(mx.float32)).item()))
            else:
                d[k] = v
        out[i] = d
    out["offset"] = cache["offset"]
    return out

def diff(a, b, label):
    bad = 0
    for i in a:
        if i == "offset":
            if a[i] != b[i]:
                print(f'{label}: cache offset {a[i]} vs {b[i]}')
                bad += 1
            continue
        ka, kb = a[i], b[i]
        if set(ka) != set(kb):
            print(f'{label}: layer {i} keys differ: {set(ka) ^ set(kb)}')
            bad += 1
            continue
        for k in ka:
            va, vb = ka[k], kb[k]
            if isinstance(va, tuple):
                if va[0] != vb[0]:
                    print(f'{label}: layer {i} {k} shape {va[0]} vs {vb[0]}')
                    bad += 1
                elif abs(va[1] - vb[1]) > max(1e-3, abs(va[1]) * 1e-6):
                    print(f'{label}: layer {i} {k} checksum {va[1]:.4f} vs {vb[1]:.4f}')
                    bad += 1
            else:
                if va != vb:
                    print(f'{label}: layer {i} {k}: {va} vs {vb}')
                    bad += 1
    print(f'{label}: {bad} differing entries')
    return bad

# Run A: prefill + 19 decode steps, snapshot, describe.
cache = engine.new_cache()
logits = engine.prefill(cache, ids)
toks = []
snap = None
snap_desc = None
logits_at = {}
for i in range(40):
    tok = int(sample_token(logits, params, ids + toks).item())
    toks.append(tok)
    logits_at[i] = logits
    if i == 19:
        snap = Qwen4Model.snapshot(cache)
        snap_desc = describe(cache)
    logits, _ = engine.model(mx.array([[tok]], dtype=mx.int32), cache)
    logits = logits[:, -1]
    mx.eval(logits)
orig_toks = list(toks)
orig_logits20 = logits_at[20]

# Restore and regenerate.
Qwen4Model.restore(cache, snap)
rest_desc = describe(cache)
diff(snap_desc, rest_desc, 'snapshot-vs-restored')

logits = logits_at[19]
toks2 = []
first_bad = None
for j in range(20):
    tok = int(sample_token(logits, params, ids + toks[:20] + toks2).item())
    toks2.append(tok)
    if tok != orig_toks[20 + j] and first_bad is None:
        first_bad = j
    logits, _ = engine.model(mx.array([[tok]], dtype=mx.int32), cache)
    logits = logits[:, -1]
    mx.eval(logits)
print('orig[20:]:', orig_toks[20:])
print('regen    :', toks2)
print('first divergent regen step:', first_bad)
