"""Qwen2.5-0.5B -> packed W4A16 model in the exact DDR layout the RTL streams.

Offline transforms (all exact algebra, no extra loss):
  * RMSNorm gamma * sqrt(D) folded into the columns of the following matrix
    (QKV <- input_layernorm, gate/up <- post_attention_layernorm, LM head <- norm)
  * q/k rows permuted per head to RoPE pair order (0,32,1,33,...,31,63)
  * gate/up rows interleaved (g0,u0,g1,u1,...)
Quantization: symmetric INT4 (group 128) or INT8 (group 64) along the input dim
(one group = one 64-byte DDR beat), per-group clip search (RTN+), scales in
block-float {sh[15:12], mant[11:0]} with one exponent E per matrix:
scale = mant * 2**(15 - sh) * 2**E. Width is per matrix (header byte 14).

DDR image (64-byte words):
  W    : global header, then per layer QKV, O, GATEUP, DOWN, then LM head
  EMB  : int16 [vocab, 896]  (28 words per row)
  ROPE : per position 2 words (cos[32], sin[32]) Q1.15
  KV   : zeros, [layer][k/v][head][CTX][2 words]
"""
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from hwops import F

D, NH, NKV, HD, FF, VOCAB, NL = 896, 14, 2, 64, 4864, 151936, 24
CTX_LOG2 = 11
CTX = 1 << CTX_LOG2
ROPE_THETA = 1e6
BEAT = 64


@dataclass
class QMat:
    wq: np.ndarray          # int8 [rows, cols] in [-8, 7]
    mant: np.ndarray        # uint16 [rows, G]
    gsh: np.ndarray         # uint8  [rows, G]
    E: int
    bias: np.ndarray = None  # int32 [rows] Q.F or None
    mid: int = 0
    sk: int = 0
    sv: int = 0
    wbits: int = 4

    @property
    def gs(self):
        return 64 if self.wbits == 8 else 128

    def dequant(self):
        s = self.mant.astype(np.float64) * np.exp2(15.0 - self.gsh.astype(np.float64) + self.E)
        r, g = s.shape
        return (self.wq.astype(np.float64).reshape(r, g, self.gs) * s[:, :, None]).reshape(r, g * self.gs)


@dataclass
class Packed:
    layers: list = field(default_factory=list)   # list of dict(qkv, o, gu, down)
    lm: QMat = None
    emb: np.ndarray = None       # int16 [VOCAB, D]
    emb_shift: int = 0
    rope_cos: np.ndarray = None  # int16 [CTX, 32]
    rope_sin: np.ndarray = None


# ---------------------------------------------------------------- quantization
def quantize_matrix(w, mid=0, bias=None, wbits=4, clip_search=(1.0, 0.95, 0.9, 0.85, 0.8), chunk=16384):
    """w float [rows, cols] -> QMat (symmetric INT4 g128 / INT8 g64, block-float scales)."""
    rows, cols = w.shape
    gs = 64 if wbits == 8 else 128
    qmin, qmax = (-128, 127) if wbits == 8 else (-8, 7)
    assert cols % gs == 0
    G = cols // gs

    # pass 1: clip-ratio search per group (minimize squared error) -> float scale
    best_s = np.empty((rows, G), dtype=np.float64)
    for r0 in range(0, rows, chunk):
        wg = np.asarray(w[r0:r0 + chunk], dtype=np.float32).reshape(-1, G, gs)
        amax = np.abs(wg).max(axis=2)
        bs, be = amax / qmax, np.full(amax.shape, np.inf, dtype=np.float32)
        for c in clip_search:
            sc = amax * c / qmax
            ss = np.where(sc == 0, 1.0, sc)[:, :, None]
            q = np.clip(np.round(wg / ss), qmin, qmax)
            err = ((q * ss - wg) ** 2).sum(axis=2)
            better = err < be
            be, bs = np.where(better, err, be), np.where(better, sc, bs)
        best_s[r0:r0 + chunk] = bs

    # block-float scales: scale = mant * 2**(15 - sh) * 2**E, mant <= 4095
    smax = best_s.max()
    E = int(math.ceil(math.log2(smax / 4095.0))) - 15 if smax > 0 else -30
    unit0 = 2.0 ** (15 + E)                       # value of mant=1 at sh=0
    with np.errstate(divide="ignore"):
        sh = np.floor(np.log2(4095.0 * unit0 / np.where(best_s == 0, 1e-300, best_s)))
    sh = np.clip(sh, 0, 15).astype(np.int64)
    mant = np.round(best_s / (unit0 * np.exp2(-sh))).astype(np.int64)
    over = mant > 4095                            # rounding overflow -> one step coarser
    sh = np.where(over, sh - 1, sh)
    mant = np.where(over, np.round(best_s / (unit0 * np.exp2(-sh))), mant).astype(np.int64)
    assert mant.max() <= 4095 and sh.min() >= 0
    sq = mant * unit0 * np.exp2(-sh)              # the scale the hardware will use

    # pass 2: quantize with the exact hardware scale
    wq = np.empty((rows, cols), dtype=np.int8)
    for r0 in range(0, rows, chunk):
        wg = np.asarray(w[r0:r0 + chunk], dtype=np.float64).reshape(-1, G, gs)
        sc = sq[r0:r0 + chunk]
        q = np.clip(np.round(wg / np.where(sc == 0, 1.0, sc)[:, :, None]), qmin, qmax)
        q = np.where(sc[:, :, None] == 0, 0, q)
        wq[r0:r0 + chunk] = q.astype(np.int8).reshape(-1, cols)

    b = None
    if bias is not None:
        b = np.clip(np.round(np.asarray(bias, np.float64) * 2 ** F), -2 ** 31, 2 ** 31 - 1).astype(np.int64)
    return QMat(wq=wq, mant=mant.astype(np.uint16), gsh=sh.astype(np.uint8), E=E, bias=b, mid=mid,
                wbits=wbits)


def rope_perm():
    """Row permutation within a 64-dim head: (0,32,1,33,...,31,63)."""
    p = np.empty(HD, dtype=np.int64)
    p[0::2] = np.arange(32)
    p[1::2] = np.arange(32) + 32
    return p


def rope_tables():
    inv = ROPE_THETA ** (-np.arange(32) * 2.0 / HD)
    ang = np.arange(CTX)[:, None] * inv[None, :]
    c = np.clip(np.round(np.cos(ang) * 32768), -32768, 32767).astype(np.int16)
    s = np.clip(np.round(np.sin(ang) * 32768), -32768, 32767).astype(np.int16)
    return c, s


# ---------------------------------------------------------------- model -> Packed
def pack_model(sd, kv_amax, wbits=4, lm_wbits=None, log=print):
    """sd: dict of float32 numpy tensors (HF names). kv_amax: [NL, 2] max|k|,|v| (calibration).
    wbits: 4 or 8 for every layer matrix; lm_wbits: LM head width (default = wbits)."""
    lm_wbits = wbits if lm_wbits is None else lm_wbits
    P = Packed()
    sqrtD = math.sqrt(D)
    perm = rope_perm()
    qperm = np.concatenate([h * HD + perm for h in range(NH)])
    kperm = np.concatenate([h * HD + perm for h in range(NKV)])
    for l in range(NL):
        pre = f"model.layers.{l}."
        g1 = sd[pre + "input_layernorm.weight"] * sqrtD
        g2 = sd[pre + "post_attention_layernorm.weight"] * sqrtD
        wq_, wk_, wv_ = (sd[pre + f"self_attn.{n}_proj.weight"] for n in "qkv")
        bq_, bk_, bv_ = (sd[pre + f"self_attn.{n}_proj.bias"] for n in "qkv")
        w_qkv = np.concatenate([wq_[qperm], wk_[kperm], wv_], axis=0) * g1[None, :]
        b_qkv = np.concatenate([bq_[qperm], bk_[kperm], bv_])
        qkv = quantize_matrix(w_qkv, mid=4 * l + 0, bias=b_qkv, wbits=wbits)
        # static KV cache shifts: int16 = rsr(x_fix, s); 1 bit margin over calibration max
        for i, name in enumerate(("sk", "sv")):
            m = float(kv_amax[l][i]) * 2.0 * 2 ** F
            setattr(qkv, name, max(0, int(math.ceil(math.log2(m / 32767.0)))))
        o = quantize_matrix(sd[pre + "self_attn.o_proj.weight"], mid=4 * l + 1, wbits=wbits)
        wg = sd[pre + "mlp.gate_proj.weight"]
        wu = sd[pre + "mlp.up_proj.weight"]
        w_gu = np.empty((2 * FF, D), dtype=np.float32)
        w_gu[0::2], w_gu[1::2] = wg, wu
        gu = quantize_matrix(w_gu * g2[None, :], mid=4 * l + 2, wbits=wbits)
        dn = quantize_matrix(sd[pre + "mlp.down_proj.weight"], mid=4 * l + 3, wbits=wbits)
        P.layers.append(dict(qkv=qkv, o=o, gu=gu, down=dn))
        log(f"  layer {l:2d}: E={qkv.E},{o.E},{gu.E},{dn.E}  sk={qkv.sk} sv={qkv.sv}")

    emb = sd["model.embed_tokens.weight"]
    gf = sd["model.norm.weight"] * sqrtD
    lm_w = sd.get("lm_head.weight", emb)
    P.lm = quantize_matrix(lm_w * gf[None, :], mid=0xFF, wbits=lm_wbits)

    emax = float(np.abs(emb).max())
    emb_exp = int(math.ceil(math.log2(emax / 32767.0)))
    P.emb = np.clip(np.round(emb / 2.0 ** emb_exp), -32768, 32767).astype(np.int16)
    P.emb_shift = emb_exp + F
    P.rope_cos, P.rope_sin = rope_tables()
    return P


# ---------------------------------------------------------------- serialization
def _hdr_beat(m: QMat):
    rows, cols = m.wq.shape
    nb = 0 if m.bias is None else (rows + 15) // 16
    v = 0xA5
    v |= rows << 32
    v |= (cols // m.gs) << 64
    v |= (m.E & 0xFF) << 72
    v |= nb << 80
    v |= (m.sk & 0xFF) << 88
    v |= (m.sv & 0xFF) << 96
    v |= (m.mid & 0xFF) << 104
    v |= (8 if m.wbits == 8 else 4) << 112
    return v.to_bytes(BEAT, "little")


def matrix_bytes(m: QMat):
    rows, cols = m.wq.shape
    out = [_hdr_beat(m)]
    if m.bias is not None:
        nb = (rows + 15) // 16
        b = np.zeros(nb * 16, dtype="<i4")
        b[:rows] = m.bias
        out.append(b.tobytes())
    # weight beats in row-major order, each beat = one group
    if m.wbits == 8:
        wbytes = m.wq.astype(np.int8).view(np.uint8).reshape(-1, 64)       # 64 x int8
    else:
        w = (m.wq.astype(np.int16) & 0xF).astype(np.uint8).reshape(-1, 128)
        wbytes = (w[:, 0::2] | (w[:, 1::2] << 4)).astype(np.uint8)      # 128 x int4
    sc = ((m.gsh.astype(np.uint16) << 12) | m.mant.astype(np.uint16)).reshape(-1)
    nbeats = wbytes.shape[0]
    for b0 in range(0, nbeats, 32):
        n = min(32, nbeats - b0)
        s = np.zeros(32, dtype="<u2")
        s[:n] = sc[b0:b0 + n]
        out.append(s.tobytes())
        out.append(wbytes[b0:b0 + n].tobytes())
    return b"".join(out)


def global_header(P: Packed):
    v = 0x5A | ((P.emb_shift & 0xFF) << 8)
    return v.to_bytes(BEAT, "little")


def write_image(P: Packed, outdir, log=print):
    """Writes w.bin, emb.bin, rope.bin and meta.json (word addresses + sizes)."""
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "w.bin"), "wb") as f:
        f.write(global_header(P))
        for L in P.layers:
            for k in ("qkv", "o", "gu", "down"):
                f.write(matrix_bytes(L[k]))
        f.write(matrix_bytes(P.lm))
        w_bytes = f.tell()
    P.emb.astype("<i2").tofile(os.path.join(outdir, "emb.bin"))
    rope = np.concatenate([P.rope_cos, P.rope_sin], axis=1).astype("<i2")   # [CTX, 64]
    rope.tofile(os.path.join(outdir, "rope.bin"))

    def align(x, a=1 << 14):
        return (x + a - 1) // a * a

    w_words = w_bytes // BEAT
    emb_words = P.emb.nbytes // BEAT
    rope_words = rope.nbytes // BEAT
    kv_words = NL * 2 * NKV * CTX * 2
    meta = dict(
        w_base=0, w_beats=w_words,
        emb_base=align(w_words), emb_words=emb_words,
        rope_base=align(align(w_words) + emb_words), rope_words=rope_words,
        kv_base=align(align(align(w_words) + emb_words) + rope_words), kv_words=kv_words,
        emb_shift=P.emb_shift, F=F, ctx=CTX,
        sk=[L["qkv"].sk for L in P.layers], sv=[L["qkv"].sv for L in P.layers],
    )
    meta["total_bytes"] = (meta["kv_base"] + kv_words) * BEAT
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"  weight stream: {w_bytes/2**20:.1f} MiB ({w_words} beats)  "
        f"total DDR image: {meta['total_bytes']/2**20:.1f} MiB")
    return meta


# ---------------------------------------------------------------- stream parser
def parse_matrix(buf, off):
    """Parse one matrix exactly like gemv_engine.v does. Returns (QMat, new_off)."""
    h = int.from_bytes(buf[off:off + BEAT], "little")
    off += BEAT
    assert h & 0xFF == 0xA5, "bad matrix magic"
    rows, bpr = (h >> 32) & 0xFFFFFFFF, (h >> 64) & 0xFF
    sx = lambda v: v - 256 if v & 0x80 else v
    E, nb = sx((h >> 72) & 0xFF), (h >> 80) & 0xFF
    sk, sv, mid = sx((h >> 88) & 0xFF), sx((h >> 96) & 0xFF), (h >> 104) & 0xFF
    wbits = 8 if ((h >> 112) & 0xFF) == 8 else 4
    gs = 64 if wbits == 8 else 128
    bias = None
    if nb:
        bias = np.frombuffer(buf[off:off + nb * BEAT], dtype="<i4")[:rows].astype(np.int64)
        off += nb * BEAT
    nbeats = rows * bpr
    wq = np.empty((nbeats, gs), dtype=np.int8)
    sc = np.empty(nbeats, dtype=np.uint16)
    for b0 in range(0, nbeats, 32):
        n = min(32, nbeats - b0)
        sc[b0:b0 + n] = np.frombuffer(buf[off:off + 64], dtype="<u2")[:n]
        off += BEAT
        wb = np.frombuffer(buf[off:off + n * BEAT], dtype=np.uint8).reshape(n, 64)
        off += n * BEAT
        if wbits == 8:
            wq[b0:b0 + n] = wb.view(np.int8)
        else:
            lo, hi = (wb & 0xF).astype(np.int8), (wb >> 4).astype(np.int8)
            lo = np.where(lo > 7, lo - 16, lo)
            hi = np.where(hi > 7, hi - 16, hi)
            wq[b0:b0 + n, 0::2], wq[b0:b0 + n, 1::2] = lo, hi
    m = QMat(wq=wq.reshape(rows, bpr * gs), mant=(sc & 0xFFF).reshape(rows, bpr),
             gsh=(sc >> 12).astype(np.uint8).reshape(rows, bpr), E=E, bias=bias, mid=mid, sk=sk, sv=sv,
             wbits=wbits)
    return m, off
