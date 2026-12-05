#!/usr/bin/env python3
"""KC705 SoC around llm_core (no CPU).

  * LiteDRAM DDR3 (K7DDRPHY, 1:4) -> three 512-bit native ports for llm_core
  * 1GbE: Etherbone (CSR access from the host) + UDP port 2000 bulk writer
          (weights/embeddings/rope straight into DDR at line rate)
  * UARTBone on the USB-UART as a fallback control path
  * CSRs: config, token in/out, perf counters

build (on the Ubuntu box with openXC7 installed):
    python3 soc.py --toolchain openxc7 --build
    python3 soc.py --toolchain openxc7 --load            # via openFPGALoader
DDR module: --sdram-module MT8KTF51264 (4 GB single rank, 4Gb x8) is the default; read your
stick's SPD (or label) and pick a matching litedram.modules class. KC705 has one CS, so a
dual-rank stick only exposes rank 0.
"""
import os

from migen import *
from litex.gen import *
from litex.build.parser import LiteXArgumentParser
from litex.soc.cores.clock import S7MMCM, S7IDELAYCTRL
from litex.soc.integration.soc_core import SoCMini
from litex.soc.integration.builder import Builder
from litex.soc.interconnect.csr import CSRStorage, CSRStatus, CSRField, AutoCSR
from litex.soc.interconnect import stream

from litex_boards.platforms import xilinx_kc705
from litedram import modules as dram_modules
from litedram.phy import s7ddrphy
from litedram.frontend.dma import LiteDRAMDMAWriter
from liteeth.phy import LiteEthPHY

HERE = os.path.dirname(os.path.abspath(__file__))
RTL = os.path.normpath(os.path.join(HERE, "..", "..", "rtl"))
UPLOAD_PORT = 2000


# CRG ---------------------------------------------------------------------------------------------
class _CRG(LiteXModule):
    def __init__(self, platform, sys_clk_freq):
        self.rst       = Signal()
        self.cd_sys    = ClockDomain()
        self.cd_sys4x  = ClockDomain()
        self.cd_idelay = ClockDomain()
        self.pll = pll = S7MMCM(speedgrade=-2)
        self.comb += pll.reset.eq(platform.request("cpu_reset") | self.rst)
        pll.register_clkin(platform.request("clk200"), 200e6)
        pll.create_clkout(self.cd_sys,    sys_clk_freq)
        pll.create_clkout(self.cd_sys4x,  4 * sys_clk_freq)
        pll.create_clkout(self.cd_idelay, 200e6)
        platform.add_false_path_constraints(self.cd_sys.clk, pll.clkin)
        self.idelayctrl = S7IDELAYCTRL(self.cd_idelay)


# UDP -> DDR bulk writer -----------------------------------------------------------------------------
class UDPDDRWriter(LiteXModule):
    """Packet = [u32 word address, little endian][N x 64-byte words].
    Counts words and keeps a 64-bit XOR fold of all data so the host can verify."""

    def __init__(self, udp_port, dram_port):
        self.words = CSRStatus(32, description="64-byte words written since clear.")
        self.xsum  = CSRStatus(64, description="XOR of all written words folded to 64 bits.")
        self.clear = CSRStorage(1, description="Write 1 to clear words/xsum.")

        self.dma  = dma  = LiteDRAMDMAWriter(dram_port, fifo_depth=32)
        self.conv = conv = stream.Converter(8, 512)      # first byte -> bits [7:0]

        src   = udp_port.source
        addr  = Signal(32)
        nhdr  = Signal(2)
        n     = Signal(32)
        xsum  = Signal(64)
        words = Signal(32)
        self.comb += [self.words.status.eq(words), self.xsum.status.eq(xsum)]

        self.fsm = fsm = FSM(reset_state="HDR")
        fsm.act("HDR",
            src.ready.eq(1),
            If(src.valid, NextValue(nhdr, nhdr + 1),
               NextValue(addr, Cat(addr[8:32], src.data)),        # LE: last byte is MSB
               If(nhdr == 3, NextValue(n, 0), NextState("DATA")),
               If(src.last, NextValue(nhdr, 0), NextState("HDR")))
        )
        fsm.act("DATA",
            conv.sink.valid.eq(src.valid),
            conv.sink.data.eq(src.data),
            src.ready.eq(conv.sink.ready),
            If(src.valid & src.ready & src.last, NextValue(nhdr, 0), NextState("HDR"))
        )
        fold = Signal(64)
        self.comb += fold.eq(Reduce("XOR", [conv.source.data[64 * i:64 * (i + 1)] for i in range(8)]))
        self.comb += [
            dma.sink.valid.eq(conv.source.valid),
            dma.sink.address.eq(addr + n),
            dma.sink.data.eq(conv.source.data),
            conv.source.ready.eq(dma.sink.ready),
        ]
        self.sync += [
            If(dma.sink.valid & dma.sink.ready,
                n.eq(n + 1), words.eq(words + 1), xsum.eq(xsum ^ fold)),
            If(self.clear.re & self.clear.storage[0], words.eq(0), xsum.eq(0)),
        ]


# llm_core wrapper ------------------------------------------------------------------------------------
class LLMCore(LiteXModule):
    def __init__(self, platform, ports, aw):
        p0, p1, p2 = ports
        self.ctrl      = CSRStorage(fields=[
            CSRField("run",       size=1, description="1: start/keep weight stream running."),
            CSRField("seq_reset", size=1, pulse=True, description="Reset position (new sequence)."),
        ])
        self.w_base    = CSRStorage(32)
        self.w_beats   = CSRStorage(32)
        self.emb_base  = CSRStorage(32)
        self.rope_base = CSRStorage(32)
        self.kv_base   = CSRStorage(32)
        self.tok_in    = CSRStorage(18, description="Write a token id to run one decode step.")
        self.tok_out   = CSRStatus(18)
        self.tok_count = CSRStatus(32, description="Increments each time tok_out is updated.")
        self.status    = CSRStatus(fields=[
            CSRField("busy", size=1), CSRField("pending", size=1),
            CSRField("err",  size=2), CSRField("pos", size=11, offset=8),
        ])
        self.cycles    = CSRStatus(32, description="Cycles of the last decode step.")

        tok_valid, tok_ready = Signal(), Signal()
        tok_out_valid, tok_out = Signal(), Signal(18)
        busy, err, pos = Signal(), Signal(2), Signal(11)
        pending = Signal()
        cnt, cyc = Signal(32), Signal(32)

        self.sync += [
            If(self.tok_in.re, pending.eq(1)).Elif(tok_valid & tok_ready, pending.eq(0)),
            If(tok_out_valid, self.tok_out.status.eq(tok_out), cnt.eq(cnt + 1),
               self.cycles.status.eq(cyc)),
            If(tok_valid & tok_ready, cyc.eq(0)).Elif(busy, cyc.eq(cyc + 1)),
        ]
        self.comb += [
            tok_valid.eq(pending),
            self.tok_count.status.eq(cnt),
            self.status.fields.busy.eq(busy), self.status.fields.pending.eq(pending),
            self.status.fields.err.eq(err), self.status.fields.pos.eq(pos),
            p0.rdata.ready.eq(1), p1.rdata.ready.eq(1),
            p0.cmd.we.eq(0), p1.cmd.we.eq(0), p2.cmd.we.eq(1),
            p0.cmd.last.eq(1), p1.cmd.last.eq(1), p2.cmd.last.eq(1),
        ]

        self.specials += Instance("llm_core",
            p_AW=aw,
            i_clk=ClockSignal("sys"), i_rst=ResetSignal("sys"),
            i_cfg_run=self.ctrl.fields.run,
            i_cfg_w_base=self.w_base.storage, i_cfg_w_beats=self.w_beats.storage,
            i_cfg_emb_base=self.emb_base.storage, i_cfg_rope_base=self.rope_base.storage,
            i_cfg_kv_base=self.kv_base.storage,
            i_seq_reset=self.ctrl.fields.seq_reset,
            i_tok_valid=tok_valid, o_tok_ready=tok_ready, i_tok_in=self.tok_in.storage,
            o_tok_out_valid=tok_out_valid, o_tok_out=tok_out, o_pos=pos, o_busy=busy, o_err=err,
            o_p0_cmd_valid=p0.cmd.valid, i_p0_cmd_ready=p0.cmd.ready, o_p0_cmd_addr=p0.cmd.addr,
            i_p0_rdata_valid=p0.rdata.valid, i_p0_rdata_data=p0.rdata.data,
            o_p1_cmd_valid=p1.cmd.valid, i_p1_cmd_ready=p1.cmd.ready, o_p1_cmd_addr=p1.cmd.addr,
            i_p1_rdata_valid=p1.rdata.valid, i_p1_rdata_data=p1.rdata.data,
            o_p2_cmd_valid=p2.cmd.valid, i_p2_cmd_ready=p2.cmd.ready, o_p2_cmd_addr=p2.cmd.addr,
            o_p2_wdata_valid=p2.wdata.valid, i_p2_wdata_ready=p2.wdata.ready,
            o_p2_wdata_data=p2.wdata.data, o_p2_wdata_we=p2.wdata.we,
        )
        platform.add_verilog_include_path(os.path.join(RTL, "common"))
        for sub in ("common", "mem", "kernels", "ctrl", "top", "luts"):
            platform.add_source_dir(os.path.join(RTL, sub))


# SoC -----------------------------------------------------------------------------------------------
class LLMSoC(SoCMini):
    def __init__(self, sys_clk_freq=125e6, sdram_module="MT8KTF51264",
                 eth_ip="192.168.1.50", **kwargs):
        platform = xilinx_kc705.Platform(toolchain=kwargs.pop("toolchain", "openxc7"))
        self.crg = _CRG(platform, sys_clk_freq)
        SoCMini.__init__(self, platform, sys_clk_freq, ident="kintex_llm KC705", **kwargs)

        # DDR3
        self.ddrphy = s7ddrphy.K7DDRPHY(platform.request("ddram"),
            memtype="DDR3", nphases=4, sys_clk_freq=sys_clk_freq)
        module = getattr(dram_modules, sdram_module)(sys_clk_freq, "1:4")
        self.add_sdram("sdram", phy=self.ddrphy, module=module, l2_cache_size=0)

        # Ethernet: Etherbone (CSRs + DDR access) + bulk UDP upload
        self.ethphy = LiteEthPHY(
            clock_pads=platform.request("eth_clocks"), pads=platform.request("eth"),
            clk_freq=sys_clk_freq)
        self.add_etherbone(phy=self.ethphy, ip_address=eth_ip)
        udp_port = self.ethcore_etherbone.udp.crossbar.get_port(UPLOAD_PORT, dw=8)
        self.upload = UDPDDRWriter(udp_port, self.sdram.crossbar.get_port(mode="write", data_width=512))

        # UART bridge (fallback control path)
        self.add_uartbone(uart_name="serial", baudrate=921600)

        # the decode engine
        ports = [self.sdram.crossbar.get_port(mode=m, data_width=512) for m in ("read", "read", "write")]
        self.llm = LLMCore(platform, ports, aw=len(ports[0].cmd.addr))

        # LEDs: busy / pending / error
        leds = platform.request_all("user_led")
        self.comb += [leds[0].eq(self.llm.status.fields.busy),
                      leds[1].eq(self.llm.status.fields.pending),
                      leds[2].eq(self.llm.status.fields.err != 0)]


def main():
    parser = LiteXArgumentParser(platform=xilinx_kc705.Platform, description="kintex_llm on KC705")
    parser.add_target_argument("--sys-clk-freq", default=125e6, type=float)
    parser.add_target_argument("--sdram-module", default="MT8KTF51264")
    parser.add_target_argument("--eth-ip", default="192.168.1.50")
    args = parser.parse_args()
    soc = LLMSoC(sys_clk_freq=args.sys_clk_freq, sdram_module=args.sdram_module,
                 eth_ip=args.eth_ip, toolchain=args.toolchain, **parser.soc_argdict)
    builder = Builder(soc, **parser.builder_argdict)
    if args.build:
        builder.build(**parser.toolchain_argdict)
    if args.load:
        prog = soc.platform.create_programmer()
        prog.load_bitstream(builder.get_bitstream_filename(mode="sram"))


if __name__ == "__main__":
    main()
