import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'

from qwen4mac.generate import Engine, SamplingParams, as_token_ids

engine = Engine(MODEL)
engine.load()
print('loaded. active mem GB:', mx.get_active_memory() / 1e9, flush=True)

filler = "The garden behind the house has rows of tomatoes, peppers, and beans. "
needle = "The secret code is BLUE-7391. Remember it carefully. "
filler_ids = as_token_ids(engine.tokenizer.encode(filler))
needle_ids = as_token_ids(engine.tokenizer.encode(needle))
print('filler tokens per rep:', len(filler_ids), 'needle:', len(needle_ids), flush=True)

def make_prompt(target):
    reps = target // (2 * len(filler_ids))
    ids = []
    for _ in range(reps):
        ids += filler_ids
    ids += needle_ids
    for _ in range(reps):
        ids += filler_ids
    q = as_token_ids(engine.tokenizer.encode("\nQuestion: what is the secret code mentioned above? Answer with just the code."))
    return ids + q

for target in [55000]:
    ids = make_prompt(target)
    cache = engine.new_cache()
    mx.reset_peak_memory()
    logits = engine.prefill(cache, ids)
    mx.eval(logits)
    peak = mx.get_peak_memory() / 1e9
    print(f'target {target}: actual {len(ids)} tokens, peak mem GB: {peak:.1f}', flush=True)
    del cache, logits
    mx.clear_cache()
print('done', flush=True)
