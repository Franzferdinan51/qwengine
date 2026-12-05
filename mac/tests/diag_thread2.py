import sys, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'
from qwen4mac.generate import Engine

engine = Engine(MODEL)
engine.load()
emb = engine.model.layers[1].ple.ple_embedding
lists = {
    'layer_multipliers': emb.layer_multipliers.tolist(),
    'head_vocab_sizes': emb.head_vocab_sizes.tolist(),
    'head_offsets': emb.head_offsets.tolist(),
}
print('constants extracted:', {k: len(v) for k, v in lists.items()}, flush=True)

def work():
    try:
        emb.layer_multipliers = mx.array(lists['layer_multipliers'], dtype=mx.int64)
        emb.head_vocab_sizes = mx.array(lists['head_vocab_sizes'], dtype=mx.int64)
        emb.head_offsets = mx.array(lists['head_offsets'], dtype=mx.int64)
        cache = engine.new_cache()
        out, _ = engine.model.forward(mx.array([[11751, 11, 321]], dtype=mx.int32), cache)
        mx.eval(out)
        print('child forward with re-created constants: OK', flush=True)
    except Exception as e:
        import traceback; traceback.print_exc()

t = threading.Thread(target=work)
t.start(); t.join()
print('done', flush=True)
