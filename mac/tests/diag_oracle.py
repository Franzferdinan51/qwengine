import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'

from qwen4mac.generate import Engine, SamplingParams, as_token_ids
from qwen4mac.verify import verify_round_greedy

engine = Engine(MODEL)
engine.load()
model = engine.model

ids = as_token_ids(engine.tokenizer.encode('The capital of France is'))
plain = list(engine.generate(ids, max_tokens=64, params=SamplingParams()))
print('plain[:16]:', plain[:16], flush=True)

# Oracle-drafter speculative loop: drafts are the plain tokens themselves.
cache = engine.new_cache()
logits = engine.prefill(cache, ids)
anchor = int(mx.argmax(logits[0]).item())
generated = [anchor]
pos = 1  # next plain index to draft from
BLOCK = 8
rounds = 0
while len(generated) < 64:
    drafts = plain[pos:pos + BLOCK - 1]
    if not drafts:
        break
    committed, accepted, _l, _t = verify_round_greedy(model, cache, anchor, drafts)
    rounds += 1
    expected = plain[pos - 1 + 1: pos - 1 + 1 + len(committed)]  # tokens after anchor
    # committed should equal plain tokens following the anchor position
    anchor_pos = pos - 1  # index in plain of the anchor token
    expected = plain[anchor_pos + 1: anchor_pos + 1 + len(committed)]
    if committed != expected:
        print(f'round {rounds}: MISMATCH committed {committed} vs expected {expected} (accepted {accepted}/{len(drafts)})')
        break
    generated += committed
    pos += len(committed)
    anchor = committed[-1]
else:
    print('oracle loop finished without mismatch')
print('generated == plain:', generated == plain[:len(generated)], 'rounds:', rounds)
print('generated[:16]:', generated[:16])
