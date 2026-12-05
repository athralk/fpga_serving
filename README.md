# kintex_llm

This project runs Qwen2.5-0.5B-Instruct decode on a Xilinx KC705 (XC7K325T + DDR3 SODIMM) using hand-written circuits. A token id goes in and a token id comes out.

Decode reads every weight once per token, so speed = weight bytes / DDR bandwidth. The design does three things to approach that limit:
- It streams the INT4 weights linearly from DDR and never stops.
- It sizes the matvec engine to exactly one 512-bit beat per clock.
- It hides every other operation inside the GEMV epilogue or under the weight FIFO.

```
docs/spec.md            formats + numerics contract (read this first)
src/rtl/common/         fifo, rounding/saturation primitive, helpers
src/rtl/mem/            DRAM reader/writer (LiteDRAM native), vecmem, aline buffer
src/rtl/kernels/        gemv_w4a16, gemv_epilogue (bias/rope/resid/swiglu/argmax),
                        norm_quant, rsqrt, sigmoid, exp2, attention, kv_pack, token_init
src/rtl/ctrl/           llm_ctrl: hardwired per-token sequencer
src/rtl/top/            llm_core: everything wired to 3 DRAM ports + token interface
src/rtl/luts/           generated ROMs (python src/golden/luts.py)
src/golden/             packer (HF -> DDR image) + bit-exact integer model + check.py
src/sim/                cocotb: full llm_core vs golden on a reduced image
src/fpga/kc705/         LiteX SoC (DDR3, Etherbone, UDP bulk upload, UARTBone) for openXC7
src/host/               upload / chat / bench / verify client
```

## Flow
```bash
# 1. golden: pack the model and check the integer pipeline against float (Windows or Linux)
#    one bitstream runs every version; the version is just which image you build/upload
python src/golden/check.py --wbits 4                 # -> build/int4/  (fastest)
python src/golden/check.py --wbits 8                 # -> build/int8/  (best quality, ~half speed)
python src/golden/check.py --wbits 4 --lm-wbits 8    # -> build/int4_lm8/ (mixed)

# 2. RTL sim (Ubuntu: verilator + cocotb)
cd src/sim && python3 mk_sim_image.py --version int4 --layers 1 --lm-rows 2048 --tokens 3 && make
#    (repeat with --version int8 to exercise the INT8 datapath)

# 3. bitstream (Ubuntu: openXC7 + LiteX)
cd src/fpga/kc705 && python3 soc.py --toolchain openxc7 --build --load

# 4. serve
litex_server --udp --udp-ip 192.168.1.50 &
python3 src/host/client.py upload --version int4     # or int8 / int4_lm8
python3 src/host/client.py verify --version int4         # FPGA tokens must equal golden_tokens.txt bit-exactly
python3 src/host/client.py chat
```
