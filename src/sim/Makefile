# cocotb: full llm_core vs golden on a reduced image.
#   python3 mk_sim_image.py --layers 1 --lm-rows 2048 --tokens 3
#   make                      # verilator (fast, recommended)
#   make SIM=icarus           # slower
SIM            ?= verilator
TOPLEVEL_LANG   = verilog
RTL             = $(abspath ../rtl)
VERILOG_SOURCES = $(wildcard $(RTL)/common/*.v $(RTL)/mem/*.v $(RTL)/kernels/*.v \
                             $(RTL)/ctrl/*.v $(RTL)/top/*.v $(RTL)/luts/*.v)
TOPLEVEL        = llm_core
COCOTB_TEST_MODULES = test_llm_core
N_LAYERS       ?= 1

ifeq ($(SIM),verilator)
  EXTRA_ARGS  += -I$(RTL)/common --public-flat-rw -Wno-fatal -Wno-WIDTH -Wno-UNUSED \
                 -GN_LAYERS=$(N_LAYERS) -O3 --x-assign fast --x-initial fast
else
  COMPILE_ARGS += -I$(RTL)/common -Pllm_core.N_LAYERS=$(N_LAYERS)
endif

include $(shell cocotb-config --makefiles)/Makefile.sim
