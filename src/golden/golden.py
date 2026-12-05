"""Bit-exact integer model of llm_core (same ops, same order, same rounding).

GoldenModel.step(tok) == what the FPGA returns for that token, bit for bit.
Also records intermediate vectors (trace) so RTL simulation can be diffed
stage by stage.
"""
import numpy as np

import hwops as hw
from hwops import F
from pack import Packed, QMat, NL, NKV, CTX, D, FF


def _gemv(m: QMat, a, M, sh_dyn, rec=None):
    acc = hw.gemv_acc(m.wq, m.mant, m.gsh, a)
    if rec is not None:
        rec.append((m.mid, acc))
    bias = m.bias if m.bias is not None else np.zeros(len(acc), dtype=np.int64)
    return acc, hw.epi_scale(acc, M, sh_dyn, m.E, bias)


def _nq(x, norm):
    """norm_quant (+ rsqrt) -> (a, M, sh_dyn)."""
    a, s, S = hw.norm_quant(x)
    if norm:
        rm, re = hw.rsqrt_unit(S)
        return a, rm, re - F
    return a, 1, -s


class GoldenModel:
    def __init__(self, P: Packed):
        self.P = P
        self.kcache = np.zeros((NL, NKV, CTX, 64), dtype=np.int64)
        self.vcache = np.zeros((NL, NKV, CTX, 64), dtype=np.int64)
        self.pos = 0
        self.trace = None
        self.accs = []           # [(matrix id, acc int64[rows])] of the last step, in stream order

    def reset(self):
        self.pos = 0

    def step(self, tok, trace=False):
        P, pos = self.P, self.pos
        tr = {} if trace else None
        rec = self.accs = []
        c, s = P.rope_cos[pos].astype(np.int64), P.rope_sin[pos].astype(np.int64)

        x = hw.rsr(P.emb[tok].astype(np.int64), -P.emb_shift, 32).astype(np.int64)
        if trace:
            tr["x_emb"] = x.copy()
        for l in range(len(P.layers)):          # fewer layers allowed (simulation images)
            L = P.layers[l]
            # ---- attention block
            a, M, shd = _nq(x, True)
            _, y = _gemv(L["qkv"], a, M, shd, rec)
            y = y.astype(object)
            for r in range(0, 1024, 2):                 # rope pairs (q and k rows)
                i = (r % 64) // 2
                y[r], y[r + 1] = hw.rope_pair(int(y[r]), int(y[r + 1]), int(c[i]), int(s[i]))
            qkv = y.astype(np.int64)
            sk, sv = L["qkv"].sk, L["qkv"].sv
            k = qkv[896:1024].reshape(NKV, 64)
            v = qkv[1024:1152].reshape(NKV, 64)
            self.kcache[l, :, pos] = hw.rsr(k, sk, 16)
            self.vcache[l, :, pos] = hw.rsr(v, sv, 16)
            o = np.zeros(D, dtype=np.int64)
            for g in range(NKV):
                q = qkv[g * 448:(g + 1) * 448].reshape(7, 64)
                o[g * 448:(g + 1) * 448] = hw.attention_group(
                    q, self.kcache[l, g, :pos + 1], self.vcache[l, g, :pos + 1], sk, sv).reshape(-1)
            a, M, shd = _nq(o, False)
            _, y = _gemv(L["o"], a, M, shd, rec)
            x = hw.sat(x.astype(object) + y.astype(object), 32).astype(np.int64)
            # ---- mlp block
            a, M, shd = _nq(x, True)
            _, y = _gemv(L["gu"], a, M, shd, rec)
            h = np.array([hw.swiglu(int(y[2 * j]), int(y[2 * j + 1])) for j in range(FF)], dtype=np.int64)
            a, M, shd = _nq(h, False)
            _, y = _gemv(L["down"], a, M, shd, rec)
            x = hw.sat(x.astype(object) + y.astype(object), 32).astype(np.int64)
            if trace:
                tr[f"qkv{l}"], tr[f"o{l}"], tr[f"h{l}"], tr[f"x{l}"] = qkv, o, h, x.copy()

        a, M, shd = _nq(x, True)
        acc = hw.gemv_acc(P.lm.wq, P.lm.mant, P.lm.gsh, a)
        rec.append((P.lm.mid, acc))
        tok_out = int(np.argmax(acc))
        # real-valued logits for diagnostics only: acc * M * 2**(E - (sh_dyn + F))
        logits = acc.astype(np.float64) * M * 2.0 ** (P.lm.E - shd - F)
        self.pos += 1
        self.trace = tr
        return tok_out, logits
