import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'

from qwen4mac.generate import Engine, as_token_ids

engine = Engine(MODEL)
engine.load()

filler_ids = as_token_ids(engine.tokenizer.encode(
    "The garden behind the house has rows of tomatoes, peppers, and beans. "))
print('filler rep tokens:', len(filler_ids), flush=True)

def mem(tag):
    a = mx.get_active_memory() / 1e9
    c = mx.get_cache_memory() / 1e9
    p = mx.get_peak_memory() / 1e9
    print(f'{tag}: active {a:.1f} GB, cache pool {c:.1f} GB, peak active {p:.1f} GB', flush=True)

mem('after load')

for target in [32000, 48000]:
    ids = (filler_ids * (target // len(filler_ids) + 1))[:target]
    cache = engine.new_cache()
    mx.reset_peak_memory()
    logits = engine.prefill(cache, ids)
    mx.eval(logits)
    mem(f'after prefill {target}')
    del cache, logits
    mx.clear_cache()
    mem(f'after clear {target}')
print('done', flush=True)
