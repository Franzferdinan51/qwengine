import sys
sys.path.insert(0, "/Users/duckets/qwengine-mac/mac")
import mlx.core as mx
from qwen4mac.gated_delta import gated_delta_ops, gated_delta_chunked, gated_delta_update

mx.random.seed(7)
B, Hk, Hv, Dk, Dv = 1, 16, 32, 128, 128
for T in (1, 5, 64, 130):
    q = mx.random.normal((B, T, Hk, Dk)) * 0.1
    k = mx.random.normal((B, T, Hk, Dk)) * 0.1
    v = mx.random.normal((B, T, Hv, Dv)) * 0.1
    a = mx.random.normal((B, T, Hv)) * 0.1
    b = mx.random.normal((B, T, Hv)) * 0.1
    A_log = mx.random.normal((Hv,)) * 0.1
    dt_bias = mx.random.normal((Hv,)) * 0.1
    state0 = mx.random.normal((B, Hv, Dv, Dk)) * 0.05
    from qwen4mac.gated_delta import compute_g_beta
    g, beta = compute_g_beta(A_log, a, b, dt_bias)
    y1, s1 = gated_delta_ops(q, k, v, g, beta, state0)
    y2, s2 = gated_delta_chunked(q, k, v, g, beta, state0)
    mx.eval(y1, s1, y2, s2)
    ey = float(mx.max(mx.abs(y1 - y2)).item())
    es = float(mx.max(mx.abs(s1 - s2)).item())
    print(f"T={T}: y max err {ey:.5f}, state max err {es:.5f}")
    assert ey < 0.05 and es < 0.05, "CHUNKED MISMATCH"
print("GDN CHUNKED == SEQUENTIAL: PASS")
