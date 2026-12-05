"""Gated DeltaNet (linear attention) math, ported from the reference
ops implementation (mlx-vlm qwen3_5/gated_delta.py, itself vendored from
mlx-lm). Decode uses the single-step ops form; prefill uses the chunked
parallel scan. A Metal kernel for the recurrent step is a P6 hardening
item; the math here is the correctness reference for it.

State layout: [B, Hv, Dv, Dk] float32. q/k have Hk heads and are repeated
to Hv value heads inside the update.
"""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import mlx.nn as nn


def compute_g_beta(A_log: mx.array, a: mx.array, b: mx.array, dt_bias: mx.array):
    """g: [B, T, Hv] decay in (0, 1]; beta: [B, T, Hv] sigmoid write strength."""
    g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    return g, mx.sigmoid(b)


def _step_ops(q, k, v, g, beta, state):
    """One recurrent step. q, k: [B, Hv, Dk]; v: [B, Hv, Dv]; g, beta: [B, Hv]."""
    state = state * g[:, :, None, None]
    kv_mem = (state * k[:, :, None, :]).sum(axis=-1)  # [B, Hv, Dv]
    delta = (v - kv_mem) * beta[:, :, None]
    state = state + k[:, :, None, :] * delta[:, :, :, None]
    y = (state * q[:, :, None, :]).sum(axis=-1)  # [B, Hv, Dv]
    return y, state


def gated_delta_ops(q, k, v, g, beta, state, collect=None):
    """Sequential form over T steps (q, k: [B, T, Hk, Dk]; v: [B, T, Hv, Dv]).

    `collect`, when given a list, receives the state after every token —
    the speculative verify path uses those snapshots to roll the cache
    back to the accepted prefix without recomputing.
    """
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if Hv // Hk > 1:
        q = mx.repeat(q, Hv // Hk, axis=2)
        k = mx.repeat(k, Hv // Hk, axis=2)
    ys = []
    for t in range(T):
        y, state = _step_ops(q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], state)
        ys.append(y)
        if collect is not None:
            collect.append(state)
    return mx.stack(ys, axis=1), state


def _invert_unit_lower(Tmat: mx.array, C: int) -> mx.array:
    X = mx.broadcast_to(mx.eye(C, dtype=mx.float32), Tmat.shape) + mx.zeros_like(Tmat)
    rows = [X[..., 0:1, :]]
    for i in range(1, C):
        Tij = Tmat[..., i : i + 1, :i]
        Xj = mx.concatenate(rows, axis=-2)
        rows.append(X[..., i : i + 1, :] - Tij @ Xj)
    return mx.concatenate(rows, axis=-2)


def gated_delta_chunked(q, k, v, g, beta, state, C: int = 64):
    """Chunked parallel scan, mathematically equal to gated_delta_ops."""
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[2], v.shape[3]
    in_dtype = v.dtype
    if Hv // Hk > 1:
        q = mx.repeat(q, Hv // Hk, axis=2)
        k = mx.repeat(k, Hv // Hk, axis=2)

    pad = (C - T % C) % C
    if pad:
        q = mx.concatenate([q, mx.zeros((B, pad, Hv, Dk), q.dtype)], axis=1)
        k = mx.concatenate([k, mx.zeros((B, pad, Hv, Dk), k.dtype)], axis=1)
        v = mx.concatenate([v, mx.zeros((B, pad, Hv, Dv), v.dtype)], axis=1)
        g = mx.concatenate([g, mx.ones((B, pad, Hv), g.dtype)], axis=1)
        beta = mx.concatenate([beta, mx.zeros((B, pad, Hv), beta.dtype)], axis=1)
    Tp = T + pad
    nC = Tp // C

    def rc(x, D):
        return x.reshape(B, nC, C, Hv, D).transpose(0, 3, 1, 2, 4).astype(mx.float32)

    q, k, v = rc(q, Dk), rc(k, Dk), rc(v, Dv)  # [B, Hv, nC, C, D]
    g = g.reshape(B, nC, C, Hv).transpose(0, 3, 1, 2)  # [B, Hv, nC, C]
    beta = beta.reshape(B, nC, C, Hv).transpose(0, 3, 1, 2)

    lcg = mx.cumsum(mx.log(mx.clip(g, 1e-6, 1.0)), axis=-1)
    cumg = mx.exp(lcg)
    lower_incl = mx.tril(mx.ones((C, C), mx.float32), 0)
    strict_lower = mx.tril(mx.ones((C, C), mx.float32), -1)
    diff = mx.where(lower_incl > 0, lcg[..., :, None] - lcg[..., None, :], -1e30)
    dr = mx.exp(diff)

    KK = k @ mx.swapaxes(k, -1, -2)
    A = beta[..., :, None] * dr * KK * strict_lower
    Tinv = _invert_unit_lower(mx.eye(C, dtype=mx.float32) + A, C)

    kbeta = (beta * cumg)[..., :, None] * k
    U0 = Tinv @ (beta[..., :, None] * v)
    Kt = Tinv @ kbeta
    M = dr * (q @ mx.swapaxes(k, -1, -2)) * lower_incl
    Qeff = cumg[..., :, None] * q - M @ Kt
    MU0 = M @ U0
    cumg_last = cumg[..., -1]
    ratio_last = mx.exp(lcg[..., -1, None] - lcg)

    S = (
        state.astype(mx.float32)
        if state is not None
        else mx.zeros((B, Hv, Dv, Dk), mx.float32)
    )
    ys = []
    for c in range(nC):
        St = mx.swapaxes(S, -1, -2)  # [B, Hv, Dk, Dv]
        ys.append(MU0[:, :, c] + Qeff[:, :, c] @ St)
        Uc = U0[:, :, c] - Kt[:, :, c] @ St
        Uscaled = ratio_last[:, :, c][..., None] * Uc
        S = cumg_last[:, :, c][..., None, None] * S + mx.swapaxes(Uscaled, -1, -2) @ k[:, :, c]
    Y = mx.stack(ys, axis=2).transpose(0, 2, 3, 1, 4).reshape(B, Tp, Hv, Dv)[:, :T]
    return Y.astype(in_dtype), S


def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None,
                       force_sequential=False, collect=None):
    """Full update: computes g/beta, dispatches step vs chunked by T.

    force_sequential routes multi-token inputs through the sequential
    form (verify rounds that need per-token state snapshots)."""
    g, beta = compute_g_beta(A_log, a, b, dt_bias)
    if q.shape[1] > 1 and not force_sequential:
        return gated_delta_chunked(q, k, v, g, beta, state)
    return gated_delta_ops(q, k, v, g, beta, state, collect=collect)
