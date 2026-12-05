"""Make a reduced DDR image for RTL simulation + matching golden vectors.

Same RTL, same formats, just fewer layers and a truncated LM head, so a whole
token simulates in ~150k cycles per layer instead of ~4M:

    python mk_sim_image.py --version int4 --layers 1 --lm-rows 2048 --tokens 3

Reads build/<version>/packed.pkl (run check.py first), writes
build/sim/{w.bin, emb.bin, rope.bin, meta.json, golden.pkl}.
golden.pkl holds, for each step, the token, the expected output token and every
GEMV row accumulator (the testbench diffs them as they leave gemv_engine).
"""
import argparse
import os
import pickle
import sys
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "golden"))
from pack import Packed, write_image          # noqa: E402
from golden import GoldenModel                # noqa: E402

BUILD = os.path.normpath(os.path.join(HERE, "..", "..", "build"))


def reduce(P: Packed, n_layers, lm_rows):
    lm = replace(P.lm, wq=P.lm.wq[:lm_rows], mant=P.lm.mant[:lm_rows], gsh=P.lm.gsh[:lm_rows])
    return Packed(layers=P.layers[:n_layers], lm=lm, emb=P.emb, emb_shift=P.emb_shift,
                  rope_cos=P.rope_cos, rope_sin=P.rope_sin)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--lm-rows", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=3)
    ap.add_argument("--first", type=int, default=9707)      # "Hello"
    ap.add_argument("--version", default="int4", help="int4 | int8 | int4_lm8 (a build/ subdir)")
    args = ap.parse_args()

    with open(os.path.join(BUILD, args.version, "packed.pkl"), "rb") as f:
        P = pickle.load(f)
    S = reduce(P, args.layers, args.lm_rows)
    out = os.path.join(BUILD, "sim")
    meta = write_image(S, out)
    meta["n_layers"] = args.layers

    gm = GoldenModel(S)
    steps, t = [], args.first
    for i in range(args.tokens):
        nxt, _ = gm.step(t)
        steps.append(dict(tok=t, out=nxt, accs=[(mid, acc.copy()) for mid, acc in gm.accs]))
        print(f"step {i}: tok {t} -> {nxt}")
        t = nxt
    with open(os.path.join(out, "golden.pkl"), "wb") as f:
        pickle.dump(dict(meta=meta, steps=steps), f)
    print("wrote", out)


if __name__ == "__main__":
    main()
