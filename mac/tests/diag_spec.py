import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mlx.core as mx

MODEL = '/Volumes/Sabrent/lmstudio-models/duckets/Qwen4-35B-A3B-MLX-mxfp4'
DRAFTER = '/Volumes/Sabrent/lmstudio-models/unsloth/Qwen4-35B-A3B-Dflash2'

from qwen4mac.generate import Engine, SamplingParams, as_token_ids
from qwen4mac.dflash import DFlash2Drafter, DFlashGenerator

engine = Engine(MODEL)
engine.load()
drafter = DFlash2Drafter(DRAFTER, engine.model)
gen = DFlashGenerator(engine, drafter, block_size=8)

ids = as_token_ids(engine.tokenizer.encode('The capital of France is'))
plain = list(engine.generate(ids, max_tokens=48, params=SamplingParams()))
spec, stats = gen.generate(ids, max_tokens=48)
print('plain:', plain)
print('spec :', spec)
for i, (a, b) in enumerate(zip(plain, spec)):
    if a != b:
        print('first divergence at index', i, ': plain', a, 'spec', b)
        print('plain context:', plain[max(0, i-4):i+3])
        print('spec  context:', spec[max(0, i-4):i+3])
        break
else:
    print('no divergence in overlap; lengths', len(plain), len(spec))
print('stats: accepted', stats.accepted, 'offered', stats.offered, 'rounds', getattr(stats, "rounds", "?"))
print('plain text:', engine.tokenizer.decode(plain))
print('spec  text:', engine.tokenizer.decode(spec))
