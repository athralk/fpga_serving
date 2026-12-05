// llm_core.v
// Qwen2.5-0.5B decode engine. One token id in, one token id out.
// Pure Verilog; the LiteX SoC instantiates it and connects three LiteDRAM
// native ports (512-bit):
//   p0 : weight stream reader (cyclic, deep FIFO -> DDR never idles)
//   p1 : aux reader (embedding row, rope row, KV cache)
//   p2 : writer (KV cache append)
// DRAM addresses are in 512-bit words. Region bases come in as config so the
// host/packer decides the memory map (see docs/spec.md).
`default_nettype none

module llm_core #(
    parameter AW        = 26,      // 2**26 x 64 B = 4 GiB
    parameter F         = 16,      // activation fixed-point fraction bits
    parameter N_LAYERS  = 24,
    parameter CTX_LOG2  = 11,      // max context 2048
    parameter WFIFO_AW  = 11       // weight FIFO depth 2048 beats (128 KiB)
)(
    input  wire          clk,
    input  wire          rst,

    // ---- config (CSRs)
    input  wire          cfg_run,          // rising: start weight stream; keep high
    input  wire [AW-1:0] cfg_w_base,
    input  wire [31:0]   cfg_w_beats,      // total beats in the weight stream
    input  wire [AW-1:0] cfg_emb_base,
    input  wire [AW-1:0] cfg_rope_base,
    input  wire [AW-1:0] cfg_kv_base,

    // ---- token interface
    input  wire          seq_reset,
    input  wire          tok_valid,
    output wire          tok_ready,
    input  wire [17:0]   tok_in,
    output wire          tok_out_valid,
    output wire [17:0]   tok_out,
    output wire [CTX_LOG2-1:0] pos,
    output wire          busy,
    output wire [1:0]    err,              // {gemv bad magic, global header bad magic}

    // ---- DRAM port 0 (weights, read)
    output wire          p0_cmd_valid,
    input  wire          p0_cmd_ready,
    output wire [AW-1:0] p0_cmd_addr,
    input  wire          p0_rdata_valid,
    input  wire [511:0]  p0_rdata_data,
    // ---- DRAM port 1 (aux, read)
    output wire          p1_cmd_valid,
    input  wire          p1_cmd_ready,
    output wire [AW-1:0] p1_cmd_addr,
    input  wire          p1_rdata_valid,
    input  wire [511:0]  p1_rdata_data,
    // ---- DRAM port 2 (write)
    output wire          p2_cmd_valid,
    input  wire          p2_cmd_ready,
    output wire [AW-1:0] p2_cmd_addr,
    output wire          p2_wdata_valid,
    input  wire          p2_wdata_ready,
    output wire [511:0]  p2_wdata_data,
    output wire [63:0]   p2_wdata_we
);
    localparam PH_IDLE = 3'd0, PH_INIT = 3'd1, PH_NQ = 3'd2, PH_GEMV = 3'd3,
               PH_KV = 3'd4, PH_ATT = 3'd5;
    localparam [9:0] L_X = 10'd0, L_QKV = 10'd128, L_O = 10'd288;

    // ================================================================ weight stream
    reg run_d;
    always @(posedge clk) run_d <= rst ? 1'b0 : cfg_run;
    wire w_valid, w_ready;
    wire [511:0] w_data;
    dram_reader #(.AW(AW), .FIFO_AW(WFIFO_AW), .CYCLIC(1)) u_wrd (
        .clk(clk), .rst(rst),
        .start(cfg_run && !run_d), .base(cfg_w_base), .len(cfg_w_beats), .busy(),
        .cmd_valid(p0_cmd_valid), .cmd_ready(p0_cmd_ready), .cmd_addr(p0_cmd_addr),
        .rdata_valid(p0_rdata_valid), .rdata_data(p0_rdata_data),
        .out_valid(w_valid), .out_ready(w_ready), .out_data(w_data));

    // ================================================================ aux reader
    wire          ar_valid;
    wire [511:0]  ar_data;
    reg           ar_ready, ar_start;
    reg  [AW-1:0] ar_base;
    reg  [31:0]   ar_len;
    dram_reader #(.AW(AW), .FIFO_AW(6), .CYCLIC(0)) u_ard (
        .clk(clk), .rst(rst),
        .start(ar_start), .base(ar_base), .len(ar_len), .busy(),
        .cmd_valid(p1_cmd_valid), .cmd_ready(p1_cmd_ready), .cmd_addr(p1_cmd_addr),
        .rdata_valid(p1_rdata_valid), .rdata_data(p1_rdata_data),
        .out_valid(ar_valid), .out_ready(ar_ready), .out_data(ar_data));

    // ================================================================ writer
    wire          kw_valid, kw_ready;
    wire [AW-1:0] kw_addr;
    wire [511:0]  kw_data;
    dram_writer #(.AW(AW)) u_wr (
        .clk(clk), .rst(rst),
        .in_valid(kw_valid), .in_ready(kw_ready), .in_addr(kw_addr), .in_data(kw_data),
        .cmd_valid(p2_cmd_valid), .cmd_ready(p2_cmd_ready), .cmd_addr(p2_cmd_addr),
        .wdata_valid(p2_wdata_valid), .wdata_ready(p2_wdata_ready),
        .wdata_data(p2_wdata_data), .wdata_we(p2_wdata_we), .idle());

    // ================================================================ memories
    reg          vm_rd_en;  reg [9:0] vm_rd_line;  wire [255:0] vm_rd_data;
    reg          vm_wr_en;  reg [9:0] vm_wr_line;  reg [7:0] vm_wr_mask; reg [255:0] vm_wr_data;
    wire         vm_amax_clr; wire [31:0] vm_amax;
    vecmem u_vm (
        .clk(clk),
        .rd_en(vm_rd_en), .rd_line(vm_rd_line), .rd_data(vm_rd_data),
        .wr_en(vm_wr_en), .wr_line(vm_wr_line), .wr_mask(vm_wr_mask), .wr_data(vm_wr_data),
        .amax_clr(vm_amax_clr), .amax(vm_amax));

    wire         al_wr_en; wire [5:0] al_wr_line; wire [2047:0] al_wr_data;
    wire         al_rd_en; wire [5:0] al_rd_line; wire [2047:0] al_rd_data;
    aline_buf u_al (
        .clk(clk), .wr_en(al_wr_en), .wr_line(al_wr_line), .wr_data(al_wr_data),
        .rd_en(al_rd_en), .rd_line(al_rd_line), .rd_data(al_rd_data));

    // ================================================================ control
    wire [2:0]  phase;
    wire [4:0]  layer;
    wire [17:0] tok;
    wire signed [7:0] emb_shift, sk, sv;
    wire ti_start, ti_done, nq_start, nq_done, rs_start, rs_done, gv_start, ep_done;
    wire kv_start, kv_done, at_start, at_done, am_valid;
    wire [9:0]  nq_base, nq_lines, gv_out_line;
    wire signed [7:0] nq_shift, gv_sh_dyn, hdr_E, hdr_sk, hdr_sv;
    wire [47:0] nq_sumsq, rs_S;
    wire [17:0] rs_rm, gv_M;
    wire [7:0]  rs_re, hdr_id;
    wire [2:0]  gv_mode;
    wire [19:0] am_idx;
    wire        ctl_w_ready, gv_s_ready, err_hdr, err_magic;

    assign w_ready = ctl_w_ready | gv_s_ready;
    assign err = {err_magic, err_hdr};

    llm_ctrl #(.F(F), .N_LAYERS(N_LAYERS), .CTX_LOG2(CTX_LOG2)) u_ctrl (
        .clk(clk), .rst(rst),
        .run(run_d), .seq_reset(seq_reset),
        .tok_valid(tok_valid), .tok_ready(tok_ready), .tok_in(tok_in),
        .tok_out_valid(tok_out_valid), .tok_out(tok_out), .pos(pos), .busy(busy),
        .err_hdr(err_hdr),
        .w_valid(w_valid), .w_ready(ctl_w_ready), .w_data(w_data),
        .phase(phase), .layer(layer), .tok(tok), .emb_shift(emb_shift),
        .vm_amax_clr(vm_amax_clr),
        .ti_start(ti_start), .ti_done(ti_done),
        .nq_start(nq_start), .nq_base(nq_base), .nq_lines(nq_lines), .nq_done(nq_done),
        .nq_shift(nq_shift), .nq_sumsq(nq_sumsq),
        .rs_start(rs_start), .rs_S(rs_S), .rs_done(rs_done), .rs_rm(rs_rm), .rs_re(rs_re),
        .gv_start(gv_start), .gv_mode(gv_mode), .gv_M(gv_M), .gv_sh_dyn(gv_sh_dyn),
        .gv_out_line(gv_out_line), .ep_done(ep_done), .am_valid(am_valid), .am_idx(am_idx),
        .hdr_sk(hdr_sk), .hdr_sv(hdr_sv), .sk(sk), .sv(sv),
        .kv_start(kv_start), .kv_done(kv_done),
        .at_start(at_start), .at_done(at_done));

    // ================================================================ kernels
    // token_init
    wire ti_ar_start; wire [AW-1:0] ti_ar_base; wire [31:0] ti_ar_len; wire ti_ar_ready;
    wire ti_wr_en; wire [9:0] ti_wr_line; wire [7:0] ti_wr_mask; wire [255:0] ti_wr_data;
    wire [511:0] rope_cos, rope_sin;
    token_init #(.AW(AW), .CTX_LOG2(CTX_LOG2)) u_ti (
        .clk(clk), .rst(rst), .start(ti_start), .tok(tok), .pos(pos), .emb_shift(emb_shift),
        .emb_base(cfg_emb_base), .rope_base(cfg_rope_base), .x_line(L_X), .done(ti_done),
        .ar_start(ti_ar_start), .ar_base(ti_ar_base), .ar_len(ti_ar_len),
        .ar_valid(ar_valid), .ar_ready(ti_ar_ready), .ar_data(ar_data),
        .vm_wr_en(ti_wr_en), .vm_wr_line(ti_wr_line), .vm_wr_mask(ti_wr_mask), .vm_wr_data(ti_wr_data),
        .rope_cos(rope_cos), .rope_sin(rope_sin));

    // norm_quant
    wire nq_rd_en; wire [9:0] nq_rd_line;
    norm_quant u_nq (
        .clk(clk), .rst(rst), .start(nq_start), .base_line(nq_base), .n_lines(nq_lines),
        .amax(vm_amax), .done(nq_done), .shift(nq_shift), .sumsq(nq_sumsq),
        .vm_rd_en(nq_rd_en), .vm_rd_line(nq_rd_line), .vm_rd_data(vm_rd_data),
        .al_wr_en(al_wr_en), .al_wr_line(al_wr_line), .al_wr_data(al_wr_data));

    rsqrt_unit u_rs (
        .clk(clk), .rst(rst), .start(rs_start), .S(rs_S),
        .done(rs_done), .rm(rs_rm), .re(rs_re));

    // gemv + epilogue
    wire        g_o_valid, g_o_last;
    wire [19:0] g_o_row;
    wire signed [63:0] g_o_acc;
    wire signed [31:0] g_o_bias;
    gemv_engine u_gemv (
        .clk(clk), .rst(rst), .start(gv_start), .busy(), .done(), .err_magic(err_magic),
        .s_valid(w_valid), .s_ready(gv_s_ready), .s_data(w_data),
        .a_rd_en(al_rd_en), .a_rd_line(al_rd_line), .a_rd_data(al_rd_data),
        .hdr_E(hdr_E), .hdr_sk(hdr_sk), .hdr_sv(hdr_sv), .hdr_id(hdr_id),
        .o_valid(g_o_valid), .o_row(g_o_row), .o_acc(g_o_acc), .o_bias(g_o_bias), .o_last(g_o_last));

    wire ep_rd_en; wire [9:0] ep_rd_line;
    wire ep_wr_en; wire [9:0] ep_wr_line; wire [7:0] ep_wr_mask; wire [255:0] ep_wr_data;
    gemv_epilogue #(.F(F)) u_ep (
        .clk(clk), .rst(rst), .start(gv_start), .mode(gv_mode), .M(gv_M), .sh_dyn(gv_sh_dyn),
        .hdr_E(hdr_E), .out_line(gv_out_line), .rope_rows(11'd1024),
        .rope_cos(rope_cos), .rope_sin(rope_sin),
        .i_valid(g_o_valid), .i_row(g_o_row), .i_acc(g_o_acc), .i_bias(g_o_bias), .i_last(g_o_last),
        .vm_rd_en(ep_rd_en), .vm_rd_line(ep_rd_line), .vm_rd_data(vm_rd_data),
        .vm_wr_en(ep_wr_en), .vm_wr_line(ep_wr_line), .vm_wr_mask(ep_wr_mask), .vm_wr_data(ep_wr_data),
        .am_valid(am_valid), .am_idx(am_idx), .done(ep_done));

    // kv_pack
    wire kv_rd_en; wire [9:0] kv_rd_line; wire [4095:0] kv_cur;
    kv_pack #(.AW(AW), .CTX_LOG2(CTX_LOG2)) u_kv (
        .clk(clk), .rst(rst), .start(kv_start), .k_line(L_QKV + 10'd112), .layer(layer),
        .pos(pos), .sk(sk), .sv(sv), .kv_base(cfg_kv_base), .done(kv_done),
        .vm_rd_en(kv_rd_en), .vm_rd_line(kv_rd_line), .vm_rd_data(vm_rd_data),
        .kv_cur(kv_cur),
        .w_valid(kw_valid), .w_ready(kw_ready), .w_addr(kw_addr), .w_data(kw_data));

    // attention
    wire at_ar_start; wire [AW-1:0] at_ar_base; wire [31:0] at_ar_len; wire at_ar_ready;
    wire at_rd_en; wire [9:0] at_rd_line;
    wire at_wr_en; wire [9:0] at_wr_line; wire [7:0] at_wr_mask; wire [255:0] at_wr_data;
    attention #(.F(F), .AW(AW), .CTX_LOG2(CTX_LOG2)) u_att (
        .clk(clk), .rst(rst), .start(at_start), .layer(layer), .pos(pos),
        .sk(sk), .sv(sv), .q_line(L_QKV), .o_line(L_O), .kv_cur(kv_cur), .kv_base(cfg_kv_base),
        .done(at_done),
        .ar_start(at_ar_start), .ar_base(at_ar_base), .ar_len(at_ar_len),
        .ar_valid(ar_valid), .ar_ready(at_ar_ready), .ar_data(ar_data),
        .vm_rd_en(at_rd_en), .vm_rd_line(at_rd_line), .vm_rd_data(vm_rd_data),
        .vm_wr_en(at_wr_en), .vm_wr_line(at_wr_line), .vm_wr_mask(at_wr_mask), .vm_wr_data(at_wr_data));

    // ================================================================ port muxes
    always @* begin
        // vecmem read
        case (phase)
        PH_NQ:   begin vm_rd_en = nq_rd_en; vm_rd_line = nq_rd_line; end
        PH_GEMV: begin vm_rd_en = ep_rd_en; vm_rd_line = ep_rd_line; end
        PH_KV:   begin vm_rd_en = kv_rd_en; vm_rd_line = kv_rd_line; end
        PH_ATT:  begin vm_rd_en = at_rd_en; vm_rd_line = at_rd_line; end
        default: begin vm_rd_en = 1'b0;     vm_rd_line = 10'd0;      end
        endcase
        // vecmem write
        case (phase)
        PH_INIT: begin vm_wr_en = ti_wr_en; vm_wr_line = ti_wr_line; vm_wr_mask = ti_wr_mask; vm_wr_data = ti_wr_data; end
        PH_GEMV: begin vm_wr_en = ep_wr_en; vm_wr_line = ep_wr_line; vm_wr_mask = ep_wr_mask; vm_wr_data = ep_wr_data; end
        PH_ATT:  begin vm_wr_en = at_wr_en; vm_wr_line = at_wr_line; vm_wr_mask = at_wr_mask; vm_wr_data = at_wr_data; end
        default: begin vm_wr_en = 1'b0; vm_wr_line = 10'd0; vm_wr_mask = 8'd0; vm_wr_data = 256'd0; end
        endcase
        // aux reader
        case (phase)
        PH_INIT: begin ar_start = ti_ar_start; ar_base = ti_ar_base; ar_len = ti_ar_len; ar_ready = ti_ar_ready; end
        PH_ATT:  begin ar_start = at_ar_start; ar_base = at_ar_base; ar_len = at_ar_len; ar_ready = at_ar_ready; end
        default: begin ar_start = 1'b0; ar_base = {AW{1'b0}}; ar_len = 32'd0; ar_ready = 1'b0; end
        endcase
    end
endmodule

`default_nettype wire
