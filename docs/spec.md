# kintex_llm — hardware/format spec

The contract between `src/rtl` (circuits), `src/golden` (packer + bit-exact model)
and `src/fpga` / `src/host` (board + serving). If one side changes, the others follow.

## Model
Qwen2.5-0.5B-Instruct:
- D=896, 24 layers, 14 q heads / 2 kv heads (GQA 7:1), head_dim 64, FFN 4864, vocab 151936.
- RMSNorm eps 1e-6 (dropped, see below), RoPE θ=1e6 (rotate-half), QKV bias, tied embeddings.

## Numerics (W4A16, all integer)
| thing | format |
|---|---|
| weights | per matrix: INT4 [-8,7] (128/beat, group 128) or INT8 [-128,127] (64/beat, group 64); group = one DDR beat |
| group scale | 16 bit `{sh[15:12], mant[11:0]}`, real = mant·2^(15−sh)·2^E, E per matrix (header) |
| activations in vecmem | int32 Q.F, F=16 |
| GEMV inputs | int16 block-float: a = rsr(x, s), s = bitlen(absmax) − 15 |
| accumulator | exact int64: Σ_groups (Σ w·a)·mant << (15−sh) |
| KV cache | int16, static per-layer shift sk/sv (QKV header): k16 = rsr(k, sk) |
| attention scores | Q.16 in log2 units, p = 2^(s−max) in Q1.15 |
| RoPE cos/sin | Q1.15 int16, table in DDR |

`rsr(x, sh, w)` (rshift_round_sat.v) rounds half up, shifts right by sh (or left if sh<0) and saturates to w bits. It is the only rounding primitive.

**RMSNorm folding.** The packer multiplies the next matrix's columns by γ·√D. The GEMV then gets `M = rm`, `sh_dyn = re − F`, where `rsqrt(Σa²) ≈ rm·2^−re`. The block-float exponent of x cancels out. eps is dropped, which is only visible for an all-zero vector. For un-normed inputs: `M = 1`, `sh_dyn = −s`.

**GEMV output:** `y = sat32(rsr(acc·M, sh_dyn − E, 32) + bias)`.

## Per-token dataflow (llm_ctrl.v)
```
pop global header -> embedding row (int16) -> x ; rope row for pos
per layer:
  NQ(x)+rsqrt -> GEMV QKV  [bias, RoPE pairs -> QKV]
  kv_pack (int16, append 8 beats to DDR) -> attention (2 groups x 7 heads) -> O
  NQ(O)       -> GEMV O     [x += y]
  NQ(x)+rsqrt -> GEMV GATEUP[h = silu(g)*u]
  NQ(h)       -> GEMV DOWN  [x += y]
NQ(x)+rsqrt -> GEMV LM-head [argmax of acc] -> token
```

## DDR image (64-byte words, `build/meta.json` has the bases)
**W (weight stream).** It is read cyclically and consumed exactly once per token.
- word 0: global header. `[7:0]=0x5A`, `[15:8]=emb_shift` (x = e·2^emb_shift).
- Then, per layer: QKV (1152×896), O (896×896), GATEUP (9728×896, rows g0,u0,g1,u1…), DOWN (896×4864).
- Then the LM head (151936×896, γ_final·√D folded).

Matrix stream layout:
- **header beat:**

  | bits | field |
  |---|---|
  | `[7:0]` | magic `0xA5` |
  | `[63:32]` | rows |
  | `[71:64]` | beats/row |
  | `[79:72]` | E |
  | `[87:80]` | n_bias_beats |
  | `[95:88]` | sk |
  | `[103:96]` | sv |
  | `[111:104]` | matrix id (layer·4+k, LM=0xFF) |

- **bias beats:** 16 × int32 Q.F each.
- **body:** `[S][W×32][S][W×32]…`
  - S = 32 group scales (u16).
  - W = 128 × int4, where element i sits at bits `[4i+3:4i]`. The rows are row-major, with consecutive groups of one row.
- **Row orders:**
  - q/k rows are permuted within each head to RoPE-pair order (0,32,1,33,…). q·k is permutation-invariant, so nothing has to be un-permuted.
  - V rows and the O columns stay in natural order.

**Other regions:**

| region | contents |
|---|---|
| EMB | int16 [151936][896], 28 words/row |
| ROPE | per position: word0 = cos[0..31], word1 = sin[0..31] |
| KV | `kv_base + ((((layer·2 + k/v)·2 + head) << 11) + pos)·2 + beat`; 2 beats = 64 × int16 |

## On-chip vector memory (vecmem lines of 8 × int32)
| region | lines |
|---|---|
| X | 0–111 |
| QKV | 128–271 (q 0–895, k 896–1023, v 1024–1151) |
| O | 288–399 |
| H | 416–1023 |

## Throughput model
- Bytes per token ≈ 255 MiB of weight stream (+ 0.5 KiB·pos·24 of KV reads).
- At 125 MHz × 64 B = 8 GB/s peak user-port bandwidth with ~75% DDR efficiency, that is ≈ 23 tok/s.
- Non-GEMV work is about 2–4k cycles per layer and is hidden by the 2048-beat weight FIFO.
