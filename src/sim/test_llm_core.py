"""cocotb testbench: whole llm_core against the bit-exact golden model.

A Python DDR model serves the three native ports from build/sim/*.bin.
Every row leaving gemv_engine (o_valid/o_acc) is compared with the golden
accumulator of the same matrix/row, so the first mismatch names the stage that
broke (norm_quant/rsqrt -> QKV, attention -> O, swiglu -> DOWN, ...).
"""
import json
import os
import pickle
import random
from collections import deque

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ReadOnly

HERE = os.path.dirname(os.path.abspath(__file__))
SIMDIR = os.path.normpath(os.path.join(HERE, "..", "..", "build", "sim"))
WORD = 64


class DDRModel:
    """Sparse 64-byte-word memory backed by the image files (memmap) + a dict for writes."""

    def __init__(self, meta):
        self.regions = []
        for name, base in (("w.bin", meta["w_base"]), ("emb.bin", meta["emb_base"]),
                           ("rope.bin", meta["rope_base"])):
            mm = np.memmap(os.path.join(SIMDIR, name), dtype=np.uint8, mode="r")
            self.regions.append((base, base + len(mm) // WORD, mm))
        self.written = {}

    def read(self, addr):
        if addr in self.written:
            return self.written[addr]
        for lo, hi, mm in self.regions:
            if lo <= addr < hi:
                o = (addr - lo) * WORD
                return int.from_bytes(bytes(mm[o:o + WORD]), "little")
        return 0

    def write(self, addr, data):
        self.written[addr] = data


async def read_port(dut, p, mem, latency=12, jitter=True):
    """Native read port: accept cmds (with random backpressure), return data after latency."""
    cmd_valid, cmd_ready = getattr(dut, f"{p}_cmd_valid"), getattr(dut, f"{p}_cmd_ready")
    cmd_addr = getattr(dut, f"{p}_cmd_addr")
    rv, rd = getattr(dut, f"{p}_rdata_valid"), getattr(dut, f"{p}_rdata_data")
    pipe = deque()
    cycle = 0
    cmd_ready.value = 1
    rv.value = 0
    while True:
        await RisingEdge(dut.clk)
        cycle += 1
        if cmd_valid.value and cmd_ready.value:
            pipe.append((cycle + latency, int(cmd_addr.value)))
        if pipe and pipe[0][0] <= cycle and (not jitter or random.random() < 0.9):
            _, a = pipe.popleft()
            rd.value = mem.read(a)
            rv.value = 1
        else:
            rv.value = 0
        cmd_ready.value = 1 if (not jitter or random.random() < 0.85) else 0


async def write_port(dut, mem):
    dut.p2_cmd_ready.value = 1
    dut.p2_wdata_ready.value = 1
    addrs = deque()
    while True:
        await RisingEdge(dut.clk)
        if dut.p2_cmd_valid.value and dut.p2_cmd_ready.value:
            addrs.append(int(dut.p2_cmd_addr.value))
        if dut.p2_wdata_valid.value and dut.p2_wdata_ready.value:
            mem.write(addrs.popleft(), int(dut.p2_wdata_data.value))


class AccChecker:
    def __init__(self, dut, steps):
        self.dut, self.steps, self.errors = dut, steps, 0
        self.step = 0
        self.mat = 0
        self.rows_seen = 0

    async def run(self):
        g = self.dut.u_gemv
        while True:
            await RisingEdge(self.dut.clk)
            await ReadOnly()
            if not int(g.o_valid.value):
                continue
            mid, acc = self.steps[self.step]["accs"][self.mat]
            row = int(g.o_row.value)
            got = g.o_acc.value.signed_integer
            if got != int(acc[row]) and self.errors < 20:
                self.errors += 1
                self.dut._log.error(f"step {self.step} matrix id {mid:#x} row {row}: "
                                    f"rtl {got} != golden {int(acc[row])}")
            self.rows_seen += 1
            if int(g.o_last.value):
                self.dut._log.info(f"step {self.step}: matrix {mid:#x} done ({self.rows_seen} rows)")
                self.rows_seen = 0
                self.mat += 1
                if self.mat == len(self.steps[self.step]["accs"]):
                    self.mat = 0
                    self.step += 1


@cocotb.test()
async def test_tokens(dut):
    gold = pickle.load(open(os.path.join(SIMDIR, "golden.pkl"), "rb"))
    meta = json.load(open(os.path.join(SIMDIR, "meta.json")))
    mem = DDRModel(meta)

    cocotb.start_soon(Clock(dut.clk, 8, units="ns").start())
    dut.rst.value = 1
    dut.cfg_run.value = 0
    dut.tok_valid.value = 0
    dut.seq_reset.value = 0
    dut.cfg_w_base.value = meta["w_base"]
    dut.cfg_w_beats.value = meta["w_beats"]
    dut.cfg_emb_base.value = meta["emb_base"]
    dut.cfg_rope_base.value = meta["rope_base"]
    dut.cfg_kv_base.value = meta["kv_base"]
    cocotb.start_soon(read_port(dut, "p0", mem))
    cocotb.start_soon(read_port(dut, "p1", mem))
    cocotb.start_soon(write_port(dut, mem))
    chk = AccChecker(dut, gold["steps"])
    cocotb.start_soon(chk.run())

    for _ in range(10):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)
    dut.cfg_run.value = 1

    for i, st in enumerate(gold["steps"]):
        while not int(dut.tok_ready.value):
            await RisingEdge(dut.clk)
        dut.tok_in.value = st["tok"]
        dut.tok_valid.value = 1
        await RisingEdge(dut.clk)
        dut.tok_valid.value = 0
        cycles = 0
        while True:
            await RisingEdge(dut.clk)
            cycles += 1
            if int(dut.tok_out_valid.value):
                break
        got = int(dut.tok_out.value)
        dut._log.info(f"step {i}: tok {st['tok']} -> rtl {got} / golden {st['out']}  "
                      f"({cycles} cycles, err={int(dut.err.value)})")
        assert int(dut.err.value) == 0, "stream header magic error"
        assert got == st["out"], "output token mismatch"
    assert chk.errors == 0, f"{chk.errors} accumulator mismatches"
