import sys, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'
from qwen4mac.generate import Engine

engine = Engine(MODEL)
engine.load()
print('engine loaded in main thread', flush=True)

def work(mode):
    try:
        if mode == 'threadlocal':
            mx.new_thread_local_stream(mx.cpu)
            mx.new_thread_local_stream(mx.gpu)
        elif mode == 'default_ctx':
            with mx.stream(mx.default_stream(mx.cpu)), mx.stream(mx.default_stream(mx.gpu)):
                cache = engine.new_cache()
                out, _ = engine.model.forward(mx.array([[11751, 11, 321]], dtype=mx.int32), cache)
                mx.eval(out)
            print(mode, 'forward OK', flush=True)
            return
        cache = engine.new_cache()
        out, _ = engine.model.forward(mx.array([[11751, 11, 321]], dtype=mx.int32), cache)
        mx.eval(out)
        print(mode, 'forward OK', flush=True)
    except Exception as e:
        print(mode, 'FAILED:', type(e).__name__, e, flush=True)

for mode in ['default_ctx']:
    t = threading.Thread(target=work, args=(mode,))
    t.start(); t.join()
print('done', flush=True)
