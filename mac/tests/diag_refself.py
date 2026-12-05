import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

PROMPT = 'Water is made of hydrogen and'
MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'
LAYERS = list(range(40))

def cosine(a, b):
    a = a.astype(mx.float32).reshape(-1)
    b = b.astype(mx.float32).reshape(-1)
    return float((mx.sum(a * b) / (mx.sqrt(mx.sum(a * a)) * mx.sqrt(mx.sum(b * b)))).item())

from mlx_vlm.utils import load
model, processor = load(MODEL)
language = model.language_model
trunk = language.model
ids = processor.tokenizer.encode(PROMPT)

# (a) batch prefill
cache = language.make_cache()
sink = []
trunk(mx.array([ids]), cache=cache, capture_layer_ids=LAYERS, hidden_sink=sink)
mx.eval(*sink)
batch_taps = {layer: sink[i][0, -1] for i, layer in enumerate(LAYERS)}

# (b) token-by-token with a fresh cache
cache2 = language.make_cache()
last_sink = []
for t, tok in enumerate(ids):
    s = []
    trunk(mx.array([[tok]]), cache=cache2, capture_layer_ids=LAYERS, hidden_sink=s)
    mx.eval(*s)
    last_sink = s
seq_taps = {layer: last_sink[i][0, -1] for i, layer in enumerate(LAYERS)}

worst = 1.0
for layer in LAYERS:
    c = cosine(batch_taps[layer], seq_taps[layer])
    worst = min(worst, c)
    if layer % 4 == 3 or c < 0.999:
        print(f'L{layer}: ref-batch vs ref-sequential cos = {c:.5f}')
print('worst layer cosine:', f'{worst:.5f}')
