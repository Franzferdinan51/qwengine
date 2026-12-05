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
cache = language.make_cache()
sink = []
hidden = trunk(mx.array([ids]), cache=cache, capture_layer_ids=LAYERS, hidden_sink=sink)
mx.eval(*sink)
ref_taps = {layer: sink[i][0, -1] for i, layer in enumerate(LAYERS)}
del model, trunk, language, cache, hidden
import gc
gc.collect()
mx.clear_cache()

from qwen4mac.generate import Engine
engine = Engine(MODEL)
engine.load()
cache = engine.new_cache()
hidden, taps = engine.model.forward(mx.array([ids], dtype=mx.int32), cache, capture_layers=set(LAYERS))
mx.eval(hidden)
for layer in LAYERS:
    print(f'L{layer}: {cosine(taps[layer][0, -1], ref_taps[layer]):.5f}')
