"""Golden check: is the hardware arithmetic right, and how much does it lose?

  1. load Qwen2.5-0.5B-Instruct (HF, fp32) and calibrate KV-cache ranges
  2. pack -> build/ (w.bin, emb.bin, rope.bin, meta.json, packed.pkl) and
     verify the stream parses back exactly like gemv_engine.v reads it
  3. teacher-force one token sequence through three models and compare:
        HF   : original float model
        QF   : float model using the *quantized* (folded) weights   -> quantization loss
        GOLD : bit-exact integer model of the RTL                   -> integer-pipeline loss
  4. free-run GOLD greedily and print the text it generates

usage: python check.py [--wbits 4|8] [--lm-wbits 4|8] [--prompt "..."] [--new 24] [--repack]
       outputs go to build/int4/, build/int8/ (or build/int4_lm8/ for mixed)
"""
import argparse
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pack import (pack_model, write_image, parse_matrix, global_header, matrix_bytes,
                  rope_perm, NL, NH, NKV, HD, D, BEAT)               # noqa: E402
from golden import GoldenModel                                       # noqa: E402

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
BUILD_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "build"))
CALIB = ("The quick brown fox jumps over the lazy dog. In 1969, Apollo 11 landed on the Moon. "
         "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n"
         "Photosynthesis converts light energy into chemical energy stored in glucose. "
         "东京是日本的首都。 Les fleurs sont belles au printemps. 1234567890 + 987654321 = ")


# ------------------------------------------------------------------ helpers
def load_hf():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
    model.eval()
    return tok, model


@torch.no_grad()
def calibrate_kv(model, tok):
    amax = np.zeros((NL, 2))
    hooks = []
    for l, layer in enumerate(model.model.layers):
        for i, proj in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj)):
            def hook(mod, inp, out, l=l, i=i):
                amax[l, i] = max(amax[l, i], out.abs().max().item())
            hooks.append(proj.register_forward_hook(hook))
    ids = tok(CALIB, return_tensors="pt").input_ids
    model(ids)
    for h in hooks:
        h.remove()
    return amax


def verify_stream(P):
    """Serialize and parse back the first layer's matrices + LM head."""
    for m in [P.layers[0][k] for k in ("qkv", "o", "gu", "down")] + [P.lm]:
        buf = matrix_bytes(m)
        m2, off = parse_matrix(buf, 0)
        assert off == len(buf), "length mismatch"
        assert np.array_equal(m.wq, m2.wq) and np.array_equal(m.mant, m2.mant)
        assert np.array_equal(m.gsh, m2.gsh) and m.E == m2.E
        assert (m.bias is None and m2.bias is None) or np.array_equal(m.bias, m2.bias)
        assert (m.sk, m.sv) == (m2.sk, m2.sv)
    print("  stream layout round-trip OK")


class QFloat:
    """Float reference that uses the dequantized, folded weights (fp32)."""

    def __init__(self, P, sd):
        t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32))
        self.L = []
        perm = rope_perm()
        qperm = np.concatenate([h * HD + perm for h in range(NH)])
        kperm = np.concatenate([h * HD + perm for h in range(NKV)])
        for l, Lq in enumerate(P.layers):
            pre = f"model.layers.{l}.self_attn."
            b = np.concatenate([sd[pre + "q_proj.bias"][qperm], sd[pre + "k_proj.bias"][kperm],
                                sd[pre + "v_proj.bias"]])
            self.L.append(dict(qkv=t(Lq["qkv"].dequant()), b=t(b), o=t(Lq["o"].dequant()),
                               gu=t(Lq["gu"].dequant()), down=t(Lq["down"].dequant())))
        self.lm = t(P.lm.dequant())
        self.emb = t(sd["model.embed_tokens.weight"])
        inv = 1e6 ** (-np.arange(32) * 2.0 / HD)
        self.inv = torch.from_numpy(inv)
        self.reset()

    def reset(self):
        self.K = [[] for _ in range(NL)]
        self.V = [[] for _ in range(NL)]
        self.pos = 0

    @staticmethod
    def _n(x):
        return x / torch.sqrt((x.double() ** 2).sum() + D * 1e-6).float()

    @torch.no_grad()
    def step(self, tok):
        ang = self.pos * self.inv
        c, s = torch.cos(ang).float(), torch.sin(ang).float()
        x = self.emb[tok].clone()
        for l, L in enumerate(self.L):
            y = L["qkv"] @ self._n(x) + L["b"]
            qk = y[:1024].view(-1, 32, 2)
            a, b = qk[..., 0].clone(), qk[..., 1].clone()
            qk[..., 0], qk[..., 1] = a * c - b * s, b * c + a * s
            q = y[:896].view(NH, HD)
            self.K[l].append(y[896:1024].view(NKV, HD))
            self.V[l].append(y[1024:].view(NKV, HD))
            K, V = torch.stack(self.K[l], 1), torch.stack(self.V[l], 1)     # [2, T, 64]
            o = torch.empty(NH, HD)
            for h in range(NH):
                g = h // 7
                p = torch.softmax(K[g] @ q[h] / 8.0, dim=0)
                o[h] = p @ V[g]
            x = x + L["o"] @ o.reshape(-1)
            gu = L["gu"] @ self._n(x)
            x = x + L["down"] @ (torch.nn.functional.silu(gu[0::2]) * gu[1::2])
        self.pos += 1
        return (self.lm @ self._n(x)).double().numpy()


def cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="What is the capital of France? Answer in one sentence.")
    ap.add_argument("--new", type=int, default=24)
    ap.add_argument("--repack", action="store_true")
    ap.add_argument("--wbits", type=int, choices=(4, 8), default=4)
    ap.add_argument("--lm-wbits", type=int, choices=(4, 8), default=None)
    args = ap.parse_args()
    lmw = args.wbits if args.lm_wbits is None else args.lm_wbits
    tag = f"int{args.wbits}" + ("" if lmw == args.wbits else f"_lm{lmw}")
    BUILD = os.path.join(BUILD_ROOT, tag)
    os.makedirs(BUILD, exist_ok=True)
    print(f"[0] version {tag} -> {BUILD}")

    t0 = time.time()
    tok, model = load_hf()
    sd = {k: v.detach().numpy() for k, v in model.state_dict().items()}
    print(f"[1] loaded {MODEL} in {time.time()-t0:.0f}s")

    pkl = os.path.join(BUILD, "packed.pkl")
    if os.path.exists(pkl) and not args.repack:
        with open(pkl, "rb") as f:
            P = pickle.load(f)
        print("[2] loaded packed model from build/packed.pkl")
    else:
        t0 = time.time()
        kv_amax = calibrate_kv(model, tok)
        P = pack_model(sd, kv_amax, wbits=args.wbits, lm_wbits=lmw)
        with open(pkl, "wb") as f:
            pickle.dump(P, f)
        print(f"[2] packed in {time.time()-t0:.0f}s")
        verify_stream(P)
        write_image(P, BUILD)

    # ---- token sequence: chat prompt + HF greedy continuation
    msgs = [{"role": "user", "content": args.prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.new, do_sample=False)
        hf_logits = model(out).logits[0].double().numpy()
    seq = out[0].tolist()
    n_prompt = ids.shape[1]
    print(f"[3] HF greedy: {tok.decode(seq[n_prompt:])!r}")

    # ---- teacher-forced comparison
    qf = QFloat(P, sd)
    gm = GoldenModel(P)
    rows = []
    t0 = time.time()
    for i, t in enumerate(seq[:-1]):
        lq = qf.step(t)
        g_tok, lg = gm.step(t)
        lh = hf_logits[i]
        rows.append((int(np.argmax(lh)), int(np.argmax(lq)), g_tok, cos(lh, lq), cos(lq, lg), cos(lh, lg)))
    dt = time.time() - t0
    r = np.array(rows)
    gen = slice(n_prompt - 1, None)
    print(f"[3] teacher-forced {len(rows)} positions ({dt/len(rows):.2f}s/token for QF+GOLD)")
    print(f"    top-1 agree  QF vs HF   : {np.mean(r[:,0]==r[:,1])*100:6.2f}%   (generated part {np.mean(r[gen,0]==r[gen,1])*100:.1f}%)")
    print(f"    top-1 agree  GOLD vs QF : {np.mean(r[:,1]==r[:,2])*100:6.2f}%   (generated part {np.mean(r[gen,1]==r[gen,2])*100:.1f}%)")
    print(f"    top-1 agree  GOLD vs HF : {np.mean(r[:,0]==r[:,2])*100:6.2f}%   (generated part {np.mean(r[gen,0]==r[gen,2])*100:.1f}%)")
    print(f"    logits cosine QF vs HF  : mean {r[:,3].mean():.5f}  min {r[:,3].min():.5f}")
    print(f"    logits cosine GOLD vs QF: mean {r[:,4].mean():.5f}  min {r[:,4].min():.5f}")
    print(f"    logits cosine GOLD vs HF: mean {r[:,5].mean():.5f}  min {r[:,5].min():.5f}")

    # ---- free-running golden (what the FPGA will output)
    gm = GoldenModel(P)
    nxt = None
    for t in seq[:n_prompt]:
        nxt, _ = gm.step(t)
    gen_ids = []
    for _ in range(args.new):
        gen_ids.append(nxt)
        if nxt in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        nxt, _ = gm.step(nxt)
    print(f"[4] GOLD greedy: {tok.decode(gen_ids)!r}")
    with open(os.path.join(BUILD, "golden_tokens.txt"), "w") as f:
        f.write(" ".join(map(str, seq[:n_prompt])) + "\n" + " ".join(map(str, gen_ids)) + "\n")


if __name__ == "__main__":
    main()
