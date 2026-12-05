"""Bit-exact Python models of every arithmetic primitive in src/rtl.

Every function here mirrors one RTL block. If you change rounding, widths or
table contents in the RTL, change it here too (and the cocotb tests catch any
divergence).
Integers are numpy int64 or Python ints (object arrays where 64 bits could
overflow).
"""
import numpy as np

from luts import RSQRT, SIGMOID, EXP2

F = 16                       # activation fraction bits (llm_core parameter F)
C_SCORE = 189098             # round(log2(e) / sqrt(64) * 2**20)


# ---------------------------------------------------------------- rshift_round_sat.v
def rsr(x, sh, out_w):
    """round-half-up right shift by sh (left if sh < 0), saturate to out_w bits.
    Works on Python ints and numpy int64/object arrays."""
    lo, hi = -(1 << (out_w - 1)), (1 << (out_w - 1)) - 1
    if isinstance(x, np.ndarray):
        if x.dtype != object:
            x = x.astype(object)
        if sh > 0:
            v = (x + (1 << (sh - 1))) >> sh
        elif sh < 0:
            v = x << min(-sh, 32)
        else:
            v = x
        return np.clip(v, lo, hi)
    x = int(x)
    if sh > 0:
        v = (x + (1 << (sh - 1))) >> sh
    elif sh < 0:
        v = x << min(-sh, 32)
    else:
        v = x
    return max(lo, min(hi, v))


def sat(x, w):
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    return np.clip(x, lo, hi) if isinstance(x, np.ndarray) else max(lo, min(hi, x))


# ---------------------------------------------------------------- llm_funcs.vh
def bitlen(v):
    return int(v).bit_length()


def bfp_shift16(amax):
    return bitlen(amax) - 15


def absmax32(x):
    return int(np.max(np.abs(x.astype(np.int64)))) if len(x) else 0


# ---------------------------------------------------------------- norm_quant.v
def norm_quant(x):
    """x: int32 Q.F vector -> (a int16 vector, shift s, sumsq)."""
    s = bfp_shift16(absmax32(x))
    a = rsr(x.astype(np.int64), s, 16).astype(np.int64)
    sumsq = int(np.sum(a * a))
    return a, s, sumsq


# ---------------------------------------------------------------- rsqrt_unit.v
def rsqrt_unit(S):
    S = max(int(S), 1)
    p = S.bit_length() - 1
    e2 = p & ~1
    mq = S >> (e2 - 16) if e2 >= 16 else S << (16 - e2)
    mq &= (1 << 18) - 1
    y0 = RSQRT[((mq >> 10) - 64) & 0xFF]
    y0sq = y0 * y0
    t = ((mq * y0sq) >> 33) & ((1 << 18) - 1)
    y1 = ((y0 * ((3 << 17) - t)) >> 18) & ((1 << 18) - 1)
    return y1, 17 + e2 // 2          # rsqrt(S) ~= rm * 2**-re


# ---------------------------------------------------------------- sigmoid_unit.v
def sigmoid_unit(x):
    x = int(x)
    fb = F - 6
    if x >= (16 << F):
        return 65536
    if x < -(16 << F):
        return 0
    idx = ((x >> fb) + 1024) & 0x7FF
    fr = x & ((1 << fb) - 1)
    base, delta = SIGMOID[idx]
    return base + ((delta * fr + (1 << (fb - 1))) >> fb)


# ---------------------------------------------------------------- exp2_unit.v
def exp2_unit(x):
    """x <= 0 in Q.16 -> p in Q1.15."""
    x = int(x)
    n = -(x >> 16)
    if n >= 16:
        return 0
    base, delta = EXP2[(x >> 6) & 0x3FF]
    e = base + ((delta * (x & 0x3F) + 32) >> 6)
    if n == 0:
        return e & 0xFFFF
    return ((e + (1 << (n - 1))) >> n) & 0xFFFF


# ---------------------------------------------------------------- gemv_engine.v
def gemv_acc(wq, mant, gsh, a):
    """wq: int8 [rows, cols] (INT4 values in [-8,7] or INT8 in [-128,127]);
    mant/gsh: [rows, G] with group size cols/G (128 for INT4, 64 for INT8); a: int16 [cols].
    Returns exact int64 acc per row:  sum_g (dot_g * mant_g) << (15 - sh_g)."""
    rows, cols = wq.shape
    G = mant.shape[1]
    gs = cols // G
    out = np.empty(rows, dtype=np.int64)
    a64 = a.astype(np.int64).reshape(G, gs)
    CH = 8192
    for r0 in range(0, rows, CH):
        w = wq[r0:r0 + CH].astype(np.int64).reshape(-1, G, gs)
        dot = np.einsum("rgk,gk->rg", w, a64)                     # |dot| < 2**29
        m = dot * mant[r0:r0 + CH].astype(np.int64)                # < 2**41
        out[r0:r0 + CH] = np.sum(m << (15 - gsh[r0:r0 + CH].astype(np.int64)), axis=1)
    return out


# ---------------------------------------------------------------- gemv_epilogue.v
def epi_scale(acc, M, sh_dyn, E, bias):
    """y = sat32(rsr(acc*M, sh_dyn - E, 32) + bias)  (object math, no overflow)."""
    prod = acc.astype(object) * int(M)
    y = rsr(prod, int(sh_dyn) - int(E), 32)
    return sat(y + bias.astype(object), 32).astype(np.int64)


def rope_pair(a, b, c, s):
    """a=x_i, b=x_{i+32}, c/s Q1.15 -> (out_i, out_{i+32})."""
    o0 = rsr(a * c - b * s, 15, 32)
    o1 = rsr(b * c + a * s, 15, 32)
    return o0, o1


def swiglu(g, u):
    sig = sigmoid_unit(g)
    s1 = (g * sig + 32768) >> 16
    return rsr(s1 * u, F, 32)


# ---------------------------------------------------------------- attention.v
def attention_group(q, k_hist, v_hist, sk, sv):
    """q: int32 [7, 64] (Q.F); k_hist/v_hist: int16 [T, 64] (cache format, T=pos+1).
    Returns int32 [7, 64] (Q.F)."""
    T = k_hist.shape[0]
    out = np.zeros((7, 64), dtype=np.int64)
    kh = k_hist.astype(object)
    vh = v_hist.astype(object)
    scores = np.zeros((7, T), dtype=object)
    for h in range(7):
        qa, sq, _ = norm_quant(q[h])
        ksh = 2 * F + 4 - sq - sk
        dot = kh.dot(qa.astype(object))                       # [T]
        scores[h] = [rsr(int(d) * C_SCORE, ksh, 32) for d in dot]
    for h in range(7):
        mx = max(scores[h])
        p = []
        for sc in scores[h]:
            df = sc - mx
            df = max(df, -(1 << 31))
            p.append(exp2_unit(df))
        psum = sum(p)
        R = (1 << 48) // psum
        acc = np.zeros(64, dtype=object)
        for t in range(T):
            acc += p[t] * vh[t]
        out[h] = [rsr(int(a) * R, 48 - sv, 32) for a in acc]
    return out
