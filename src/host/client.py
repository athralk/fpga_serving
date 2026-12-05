#!/usr/bin/env python3
"""Host side of kintex_llm: upload the DDR image, then chat.

  python3 client.py upload --version int4      # or int8; once per power-up / switch
  python3 client.py verify --version int4      # FPGA tokens == golden tokens, bit-exact
  python3 client.py chat
  python3 client.py bench -n 64                # tok/s
The bitstream is the same for both versions: the weight width is in each matrix header.

Control path: LiteX Etherbone through `litex_server --udp --udp-ip 192.168.1.50`
(or `litex_server --uart --uart-port /dev/ttyUSB0 --uart-baudrate 921600`).
Bulk path   : raw UDP to port 2000: [u32 word address][N x 64-byte words].
The FPGA does tokens only; tokenization stays here.
"""
import argparse
import json
import os
import socket
import struct
import sys
import time

import numpy as np

WORD = 64
WORDS_PER_PKT = 22            # 4 + 22*64 = 1412 B payload (fits a 1500 MTU)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def connect():
    from litex import RemoteClient
    bus = RemoteClient()
    bus.open()
    return bus


def csr(bus, name):
    return getattr(bus.regs, name)


# ------------------------------------------------------------------ upload
def send_region(sock, ip, word_addr, data, rate_mbps):
    data = data + b"\0" * (-len(data) % WORD)
    n_words = len(data) // WORD
    pkt_words = WORDS_PER_PKT
    gap = (pkt_words * WORD * 8) / (rate_mbps * 1e6)
    t_next = time.perf_counter()
    for w0 in range(0, n_words, pkt_words):
        n = min(pkt_words, n_words - w0)
        sock.sendto(struct.pack("<I", word_addr + w0) + data[w0 * WORD:(w0 + n) * WORD], (ip, 2000))
        t_next += gap
        while time.perf_counter() < t_next:
            pass
    return n_words


def xor_fold(data):
    a = np.frombuffer(data + b"\0" * (-len(data) % WORD), dtype="<u8")
    return int(np.bitwise_xor.reduce(a)) if len(a) else 0


def upload(args):
    meta = json.load(open(os.path.join(args.build, "meta.json")))
    bus = connect()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    regions = [("w.bin", meta["w_base"]), ("emb.bin", meta["emb_base"]), ("rope.bin", meta["rope_base"])]
    csr(bus, "llm_ctrl").write(0)                      # stop the weight stream while writing
    for fname, base in regions:
        data = open(os.path.join(args.build, fname), "rb").read()
        for attempt in range(5):
            csr(bus, "upload_clear").write(1)
            t0 = time.time()
            n = send_region(sock, args.ip, base, data, args.rate)
            time.sleep(0.2)
            got, xs = csr(bus, "upload_words").read(), csr(bus, "upload_xsum").read()
            ok = got == n and xs == xor_fold(data)
            print(f"{fname}: {n} words in {time.time()-t0:.1f}s  "
                  f"({len(data)/(time.time()-t0)/1e6:.0f} MB/s)  {'OK' if ok else f'FAIL got={got}'}")
            if ok:
                break
            args.rate *= 0.7                            # dropped packets -> slow down and retry
        else:
            sys.exit("upload failed")
    # KV region needs no init (only positions < pos are ever read)
    configure(bus, meta)
    bus.close()


def configure(bus, meta):
    csr(bus, "llm_w_base").write(meta["w_base"])
    csr(bus, "llm_w_beats").write(meta["w_beats"])
    csr(bus, "llm_emb_base").write(meta["emb_base"])
    csr(bus, "llm_rope_base").write(meta["rope_base"])
    csr(bus, "llm_kv_base").write(meta["kv_base"])
    csr(bus, "llm_ctrl").write(0)
    csr(bus, "llm_ctrl").write(1)                      # rising edge starts the weight stream


# ------------------------------------------------------------------ decode
class FPGA:
    def __init__(self, bus):
        self.bus = bus
        self.count = csr(bus, "llm_tok_count").read()

    def reset(self):
        csr(self.bus, "llm_ctrl").write(1 | 2)         # run + seq_reset pulse

    def step(self, tok):
        csr(self.bus, "llm_tok_in").write(tok)
        while True:
            c = csr(self.bus, "llm_tok_count").read()
            if c != self.count:
                self.count = c
                return csr(self.bus, "llm_tok_out").read()

    def cycles(self):
        return csr(self.bus, "llm_cycles").read()

    def status(self):
        s = csr(self.bus, "llm_status").read()
        return dict(busy=s & 1, pending=(s >> 1) & 1, err=(s >> 2) & 3, pos=(s >> 8) & 0x7FF)


def chat(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    bus = connect()
    fpga = FPGA(bus)
    history = []
    print("kintex_llm chat (empty line to quit)")
    while True:
        try:
            user = input("> ").strip()
        except EOFError:
            break
        if not user:
            break
        history.append({"role": "user", "content": user})
        ids = tok.apply_chat_template(history, add_generation_prompt=True)
        fpga.reset()                                   # simple: re-prefill the whole history
        t0 = time.time()
        nxt = None
        for t in ids:
            nxt = fpga.step(t)
        t1 = time.time()
        out = []
        while nxt not in stop and len(out) < args.max_new:
            out.append(nxt)
            sys.stdout.write(tok.decode([nxt]))
            sys.stdout.flush()
            nxt = fpga.step(nxt)
        t2 = time.time()
        print(f"\n[prefill {len(ids)} tok {len(ids)/(t1-t0):.1f} tok/s | "
              f"decode {len(out)} tok {len(out)/max(t2-t1,1e-9):.1f} tok/s | "
              f"last step {fpga.cycles()} cycles]")
        history.append({"role": "assistant", "content": tok.decode(out)})
    bus.close()


def bench(args):
    bus = connect()
    fpga = FPGA(bus)
    fpga.reset()
    t, cyc = 151643, []
    t0 = time.time()
    for _ in range(args.n):
        t = fpga.step(t)
        cyc.append(fpga.cycles())
    dt = time.time() - t0
    c = np.array(cyc)
    print(f"{args.n} steps in {dt:.2f}s -> {args.n/dt:.1f} tok/s (incl. host round trips)")
    print(f"cycles/token: first {c[0]}, median {int(np.median(c))}, last {c[-1]}  "
          f"-> {args.clk/np.median(c):.1f} tok/s at {args.clk/1e6:.0f} MHz on-chip")
    print("status:", fpga.status())
    bus.close()


def verify(args):
    """Feed the golden token sequence (build/golden_tokens.txt) and diff."""
    lines = open(os.path.join(args.build, "golden_tokens.txt")).read().split("\n")
    prompt = list(map(int, lines[0].split()))
    gold = list(map(int, lines[1].split()))
    bus = connect()
    fpga = FPGA(bus)
    fpga.reset()
    for t in prompt:
        nxt = fpga.step(t)
    got = []
    for _ in gold:
        got.append(nxt)
        nxt = fpga.step(nxt)
    match = sum(a == b for a, b in zip(got, gold))
    print(f"golden {gold}\nfpga   {got}\n{match}/{len(gold)} tokens match "
          f"({'BIT-EXACT' if got == gold else 'MISMATCH'})")
    bus.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["upload", "chat", "bench", "verify"])
    ap.add_argument("--version", default="int4", help="int4 | int8 | int4_lm8 (a build/ subdir)")
    ap.add_argument("--build", default=None, help="override: path to an image directory")
    ap.add_argument("--ip", default="192.168.1.50")
    ap.add_argument("--rate", type=float, default=400.0, help="upload rate, Mbit/s")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--clk", type=float, default=125e6)
    args = ap.parse_args()
    if args.build is None:
        args.build = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", args.version)
    {"upload": upload, "chat": chat, "bench": bench, "verify": verify}[args.cmd](args)


if __name__ == "__main__":
    main()
