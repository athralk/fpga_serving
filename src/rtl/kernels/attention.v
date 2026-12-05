// attention.v
// Decode attention for one layer, GQA 14:2 (7 query heads share each KV head).
// For each KV group g in {0,1}:
//   Q_AMAX/Q_LOAD : quantize the 7 q heads to int16 block-float (per-head shift)
//   K_PASS        : stream K[0..pos-1] from DDR + K[pos] from kv_cur (2 beats/token).
//                   One K beat feeds 7 heads x 32 dims = 224 MACs (shared array).
//                   score s2 = rsr(q.k * C, 2F+4 - s_q - sk)   (log2 domain, Q.16)
//                   C = round(log2(e)/sqrt(64) * 2**20) = 189098
//   P_PASS        : p = exp2(s2 - max)  (Q1.15), written back over the scores; sum p
//   V_PASS        : stream V the same way, acc[h][d] += p[h] * v[d]   (48-bit)
//   OUT           : R = floor(2**48 / sum_p);  o = rsr(acc * R, 48 - sv)  -> vecmem O
// Two-pass softmax (no online rescaling) keeps it simple and exact.
`default_nettype none

module attention #(
    parameter F        = 16,
    parameter AW       = 26,
    parameter CTX_LOG2 = 11
)(
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    input  wire [4:0]    layer,
    input  wire [CTX_LOG2-1:0] pos,           // tokens already cached (= current index)
    input  wire signed [7:0] sk,
    input  wire signed [7:0] sv,
    input  wire [9:0]    q_line,
    input  wire [9:0]    o_line,
    input  wire [4095:0] kv_cur,
    input  wire [AW-1:0] kv_base,
    output reg           done,

    output reg           ar_start,
    output reg  [AW-1:0] ar_base,
    output reg  [31:0]   ar_len,
    input  wire          ar_valid,
    output wire          ar_ready,
    input  wire [511:0]  ar_data,

    output reg           vm_rd_en,
    output reg  [9:0]    vm_rd_line,
    input  wire [255:0]  vm_rd_data,
    output reg           vm_wr_en,
    output reg  [9:0]    vm_wr_line,
    output reg  [7:0]    vm_wr_mask,
    output reg  [255:0]  vm_wr_data
);
    `include "llm_funcs.vh"

    localparam NH = 7;
    localparam [17:0] C_SCORE = 18'd189098;
    localparam CTX = 1 << CTX_LOG2;
    localparam signed [7:0] KSH0 = 2*F + 4;

    localparam S_IDLE = 4'd0,  S_QAMAX = 4'd1, S_QSH = 4'd2,  S_QLOAD = 4'd3,
               S_KST  = 4'd4,  S_KPASS = 4'd5, S_KDRN = 4'd6, S_PPASS = 4'd7,
               S_VST  = 4'd8,  S_VPASS = 4'd9, S_VDRN = 4'd10, S_RECIP = 4'd11,
               S_OUT  = 4'd12, S_ODRN = 4'd13, S_NEXT = 4'd14;

    reg [3:0]  st;
    reg        g;                 // kv group
    reg [7:0]  cnt;               // generic counter
    reg [CTX_LOG2:0] t;           // token index in K/V pass
    reg        b;                 // beat within token
    reg [CTX_LOG2:0] npos;        // pos + 1 tokens total

    // ------------------------------------------------------------------
    // q registers: 7 heads x 64 dims x int16
    reg [NH*64*16-1:0] qreg;
    reg [31:0]         qamax [0:NH-1];
    reg signed [7:0]   sq    [0:NH-1];

    // q line read pipeline
    reg        qv1;
    reg [5:0]  qi0, qi1;          // line index 0..55 (issued / arriving)
    wire [2:0] qh1 = qi1[5:3];    // head of the arriving line
    integer i0, h0, h1, d1, h2, i2, h3, h4;

    reg  signed [7:0] qsh_sel;
    always @* begin
        qsh_sel = 8'sd0;
        for (h0 = 0; h0 < NH; h0 = h0 + 1) if (qh1 == h0) qsh_sel = sq[h0];
    end
    wire [127:0] q8;
    wire [31:0]  la8 [0:7];
    genvar l;
    generate
        for (l = 0; l < 8; l = l + 1) begin : g_ql
            wire signed [15:0] qv;
            rshift_round_sat #(.IN_W(32), .OUT_W(16)) u_q (
                .x(vm_rd_data[32*l +: 32]), .sh(qsh_sel), .y(qv));
            assign q8[16*l +: 16] = qv;
            assign la8[l] = abs32(vm_rd_data[32*l +: 32]);
        end
    endgenerate
    reg [31:0] lmax;
    always @* begin
        lmax = 32'd0;
        for (i0 = 0; i0 < 8; i0 = i0 + 1) if (la8[i0] > lmax) lmax = la8[i0];
    end

    // ------------------------------------------------------------------
    // beat source: DDR for t < pos, kv_cur for t == pos
    wire kmode     = (st == S_KPASS);
    wire use_cur   = (t == {1'b0, pos});
    wire [1:0] cur_sel = {~kmode, g};           // 0:K h0, 1:K h1, 2:V h0, 3:V h1
    wire [511:0] cur_beat = kv_cur[1024*cur_sel + 512*b +: 512];
    wire in_pass   = (st == S_KPASS) || (st == S_VPASS);
    wire more      = (t != npos);
    reg  p_ok;                                  // V pass: p line for t is ready
    wire src_valid = use_cur ? 1'b1 : ar_valid;
    wire beat_fire = in_pass && more && src_valid && (kmode || p_ok);
    assign ar_ready = in_pass && more && !use_cur && (kmode || p_ok);
    wire [511:0] beat_data = use_cur ? cur_beat : ar_data;

    // ------------------------------------------------------------------
    // score / p memory: CTX lines x 7 x 32b
    reg  [NH*32-1:0] smem [0:CTX-1];
    reg  [NH*32-1:0] s_q;
    reg              s_rd_en;
    reg  [CTX_LOG2-1:0] s_rd_addr;
    reg              s_wr_en;
    reg  [CTX_LOG2-1:0] s_wr_addr;
    reg  [NH*32-1:0] s_wr_data;
    always @(posedge clk) if (s_wr_en) smem[s_wr_addr] <= s_wr_data;
    always @(posedge clk) if (s_rd_en) s_q <= smem[s_rd_addr];

    // ------------------------------------------------------------------
    // shared 224-multiplier array (stage m1 -> m2)
    reg              m1v, m1k, m1b, m1last;
    reg  [CTX_LOG2:0] m1t;
    reg  [511:0]     m1d;
    reg  [NH*16-1:0] m1p;          // p values for V pass
    reg  [NH*32*33-1:0] m2;        // products
    reg              m2v, m2k, m2b, m2last;
    reg  [CTX_LOG2:0] m2t;

    always @(posedge clk) begin
        m1v <= beat_fire && !rst;
        m1k <= kmode; m1b <= b; m1t <= t;
        m1last <= (t == npos - 1) && b;
        m1d <= beat_data;
        for (h1 = 0; h1 < NH; h1 = h1 + 1) m1p[16*h1 +: 16] <= s_q[32*h1 +: 16];

        m2v <= m1v && !rst; m2k <= m1k; m2b <= m1b; m2t <= m1t; m2last <= m1last;
        for (h1 = 0; h1 < NH; h1 = h1 + 1)
            for (d1 = 0; d1 < 32; d1 = d1 + 1)
                m2[33*(32*h1+d1) +: 33] <= (m1k ? $signed(qreg[16*(64*h1 + 32*m1b + d1) +: 16])
                                              : $signed({1'b0, m1p[16*h1 +: 16]}))
                                         * $signed(m1d[16*d1 +: 16]);
    end

    // ---- K path: per-head adder trees 32 -> 4 -> 1, pair beats, * C, shift
    reg  [NH*4*36-1:0] k3;
    reg  [NH*37-1:0]   k4;
    reg  [NH*38-1:0]   k5;            // dot (both beats)
    reg  [NH*37-1:0]   kpart;         // beat 0 partials
    reg  [NH*56-1:0]   k6;
    reg  k3v, k3b, k3l, k4v, k4b, k4l, k5v, k5l, k6v, k6l, k7v, k7l;
    reg  [CTX_LOG2:0] k3t, k4t, k5t, k6t, k7t;
    reg  [NH*32-1:0] k7;
    wire [NH*32-1:0] k6s;
    reg  signed [7:0] ksh [0:NH-1];
    reg  [NH*32-1:0] smax;

    generate
        for (l = 0; l < NH; l = l + 1) begin : g_ksh
            wire signed [31:0] sc;
            rshift_round_sat #(.IN_W(56), .OUT_W(32)) u_s (
                .x(k6[56*l +: 56]), .sh(ksh[l]), .y(sc));
            assign k6s[32*l +: 32] = sc;
        end
    endgenerate

    always @(posedge clk) begin
        for (h2 = 0; h2 < NH; h2 = h2 + 1) begin
            for (i2 = 0; i2 < 4; i2 = i2 + 1)
                k3[36*(4*h2+i2) +: 36] <=
                    $signed(m2[33*(32*h2+8*i2+0) +: 33]) + $signed(m2[33*(32*h2+8*i2+1) +: 33]) +
                    $signed(m2[33*(32*h2+8*i2+2) +: 33]) + $signed(m2[33*(32*h2+8*i2+3) +: 33]) +
                    $signed(m2[33*(32*h2+8*i2+4) +: 33]) + $signed(m2[33*(32*h2+8*i2+5) +: 33]) +
                    $signed(m2[33*(32*h2+8*i2+6) +: 33]) + $signed(m2[33*(32*h2+8*i2+7) +: 33]);
            k4[37*h2 +: 37] <= $signed(k3[36*(4*h2+0) +: 36]) + $signed(k3[36*(4*h2+1) +: 36]) +
                              $signed(k3[36*(4*h2+2) +: 36]) + $signed(k3[36*(4*h2+3) +: 36]);
            if (k4v && !k4b) kpart[37*h2 +: 37] <= k4[37*h2 +: 37];
            k5[38*h2 +: 38] <= $signed(kpart[37*h2 +: 37]) + $signed(k4[37*h2 +: 37]);
            k6[56*h2 +: 56] <= $signed(k5[38*h2 +: 38]) * $signed({1'b0, C_SCORE});
        end
        k3v <= m2v && m2k && !rst; k3b <= m2b; k3t <= m2t; k3l <= m2last;
        k4v <= k3v && !rst;        k4b <= k3b; k4t <= k3t; k4l <= k3l;
        k5v <= k4v && k4b && !rst; k5t <= k4t; k5l <= k4l;
        k6v <= k5v && !rst;        k6t <= k5t; k6l <= k5l;
        k7v <= k6v && !rst;        k7t <= k6t; k7l <= k6l;
        k7  <= k6s;
    end

    // ---- P path: exp2 units
    reg              pr_v, pr_l;              // score line read issued
    reg  [CTX_LOG2:0] pr_t;
    reg              pr2_v, pr2_l;            // score line valid in s_q
    reg  [CTX_LOG2:0] pr2_t;
    wire [NH*32-1:0] pdiff;
    reg  [NH*32-1:0] px;
    reg              px_v, px_l;
    reg  [CTX_LOG2:0] px_t;
    wire [NH*16-1:0] pe;
    wire [NH-1:0]    pe_v;
    reg  [CTX_LOG2:0] pe_t1, pe_t2, pe_t3;
    reg              pe_l1, pe_l2, pe_l3;
    reg  [NH*27-1:0] psum;
    generate
        for (l = 0; l < NH; l = l + 1) begin : g_pdiff
            wire signed [32:0] df = $signed(s_q[32*l +: 32]) - $signed(smax[32*l +: 32]);
            assign pdiff[32*l +: 32] = (df < -33'sh0_8000_0000) ? 32'sh8000_0000 : df[31:0];
        end
        for (l = 0; l < NH; l = l + 1) begin : g_exp
            exp2_unit u_e (.clk(clk), .in_valid(px_v), .x(px[32*l +: 32]),
                           .out_valid(pe_v[l]), .p(pe[16*l +: 16]));
        end
    endgenerate

    // ---- V path accumulators (448 x 48b), shift-chain readout
    wire [NH*64*48-1:0] acc_bus;
    reg  acc_clr;
    wire acc_shift = (st == S_OUT);
    generate
        genvar ah, ad;
        for (ah = 0; ah < NH; ah = ah + 1) begin : g_ah
            for (ad = 0; ad < 64; ad = ad + 1) begin : g_ad
                reg signed [47:0] a;
                always @(posedge clk) begin
                    if (acc_clr) a <= 48'sd0;
                    else if (acc_shift)
                        a <= (ah*64+ad == NH*64-1) ? 48'sd0 : $signed(acc_bus[48*(ah*64+ad+1) +: 48]);
                    else if (m2v && !m2k && (m2b == ad[5]))
                        a <= a + $signed(m2[33*(32*ah + ad%32) +: 33]);
                end
                assign acc_bus[48*(ah*64+ad) +: 48] = a;
            end
        end
    endgenerate

    // ---- reciprocal (restoring divider 2**48 / sum)
    reg  [33:0] R [0:NH-1];
    reg  [27:0] dv_rem;
    reg  [33:0] dv_q;
    reg  [26:0] dv_d;
    reg  [5:0]  dv_i;
    reg  [2:0]  dv_h;
    wire [27:0] dv_sh = {dv_rem[26:0], (dv_i == 6'd48)};   // numerator = 2**48 (bit 48 only)
    wire        dv_ge = dv_sh >= {1'b0, dv_d};

    // ---- output
    reg  [8:0]  oi;
    reg  signed [82:0] oprod;
    reg         ov;
    reg  [8:0]  oi1;
    reg  [33:0] rsel;
    wire signed [31:0] oval;
    rshift_round_sat #(.IN_W(83), .OUT_W(32)) u_o (.x(oprod), .sh(8'sd48 - sv), .y(oval));
    always @* begin
        rsel = 34'd0;
        for (h4 = 0; h4 < NH; h4 = h4 + 1) if (oi[8:6] == h4) rsel = R[h4];
    end
    wire [9:0] oelem = {g, 9'd0} - {g, 6'd0} + {1'b0, oi1};   // g*448 + i

    // ------------------------------------------------------------------
    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE; done <= 1'b0; ar_start <= 1'b0;
            vm_rd_en <= 1'b0; vm_wr_en <= 1'b0; qv1 <= 1'b0;
            s_rd_en <= 1'b0; s_wr_en <= 1'b0; pr_v <= 1'b0; pr2_v <= 1'b0; px_v <= 1'b0;
            acc_clr <= 1'b0; ov <= 1'b0; p_ok <= 1'b0;
        end else begin
            done <= 1'b0; ar_start <= 1'b0; vm_rd_en <= 1'b0; vm_wr_en <= 1'b0;
            s_rd_en <= 1'b0; s_wr_en <= 1'b0; acc_clr <= 1'b0;
            pr_v <= 1'b0; px_v <= 1'b0; ov <= 1'b0;

            // q line pipeline (data valid one cycle after vm_rd_en)
            qv1 <= vm_rd_en;
            qi1 <= qi0;

            // K scores: write line, track max
            if (k7v) begin
                s_wr_en <= 1'b1; s_wr_addr <= k7t[CTX_LOG2-1:0]; s_wr_data <= k7;
                for (h3 = 0; h3 < NH; h3 = h3 + 1)
                    if (k7t == 0 || $signed(k7[32*h3 +: 32]) > $signed(smax[32*h3 +: 32]))
                        smax[32*h3 +: 32] <= k7[32*h3 +: 32];
            end

            // P: score line arrives -> subtract max (sat) -> exp2
            pr2_v <= pr_v; pr2_t <= pr_t; pr2_l <= pr_l;
            if (pr2_v) begin
                px_v <= 1'b1; px_t <= pr2_t; px_l <= pr2_l;
                px <= pdiff;
            end
            pe_t1 <= px_t; pe_t2 <= pe_t1; pe_t3 <= pe_t2;
            pe_l1 <= px_l && px_v; pe_l2 <= pe_l1; pe_l3 <= pe_l2;
            if (pe_v[0]) begin
                s_wr_en <= 1'b1; s_wr_addr <= pe_t3[CTX_LOG2-1:0];
                for (h3 = 0; h3 < NH; h3 = h3 + 1) begin
                    s_wr_data[32*h3 +: 32] <= {16'd0, pe[16*h3 +: 16]};
                    psum[27*h3 +: 27] <= psum[27*h3 +: 27] + {11'd0, pe[16*h3 +: 16]};
                end
            end

            // output pipeline write
            if (ov) begin
                vm_wr_en   <= 1'b1;
                vm_wr_line <= o_line + oelem[9:3];
                vm_wr_mask <= 8'd1 << oelem[2:0];
                vm_wr_data <= {8{oval}};
            end

            case (st)
            S_IDLE: if (start) begin
                g <= 1'b0; npos <= {1'b0, pos} + 1'b1;
                cnt <= 8'd0;
                for (h3 = 0; h3 < NH; h3 = h3 + 1) qamax[h3] <= 32'd0;
                st <= S_QAMAX;
            end

            // ---- q absmax per head (56 lines)
            S_QAMAX: begin
                if (cnt < 8'd56) begin
                    vm_rd_en <= 1'b1; vm_rd_line <= q_line + {g, 3'b000} * 7 + cnt;
                    qi0 <= cnt[5:0];
                    cnt <= cnt + 8'd1;
                end
                if (qv1) begin
                    for (h3 = 0; h3 < NH; h3 = h3 + 1)
                        if (qh1 == h3 && lmax > qamax[h3]) qamax[h3] <= lmax;
                    if (qi1 == 6'd55) st <= S_QSH;
                end
            end
            S_QSH: begin
                for (h3 = 0; h3 < NH; h3 = h3 + 1) begin
                    sq[h3]  <= bfp_shift16(qamax[h3]);
                    ksh[h3] <= KSH0 - bfp_shift16(qamax[h3]) - sk;
                end
                cnt <= 8'd0;
                st <= S_QLOAD;
            end
            S_QLOAD: begin
                if (cnt < 8'd56) begin
                    vm_rd_en <= 1'b1; vm_rd_line <= q_line + {g, 3'b000} * 7 + cnt;
                    qi0 <= cnt[5:0];
                    cnt <= cnt + 8'd1;
                end
                if (qv1) begin
                    qreg[128*qi1 +: 128] <= q8;
                    if (qi1 == 6'd55) st <= S_KST;
                end
            end

            // ---- K pass
            S_KST: begin
                if (pos != 0) begin
                    ar_start <= 1'b1;
                    ar_base  <= kv_base + ({{(AW-7){1'b0}}, layer, 1'b0, g} << (CTX_LOG2 + 1));
                    ar_len   <= {{(31-CTX_LOG2){1'b0}}, pos, 1'b0};
                end
                t <= 0; b <= 1'b0;
                st <= S_KPASS;
            end
            S_KPASS: begin
                if (beat_fire) begin
                    b <= ~b;
                    if (b) t <= t + 1'b1;
                end
                if (!more) st <= S_KDRN;
            end
            S_KDRN: if (k7v && k7l) begin        // last score written next cycle
                t <= 0; st <= S_PPASS;
                psum <= 0;
            end

            // ---- P pass (exp2, sum)
            S_PPASS: begin
                if (t != npos) begin
                    s_rd_en <= 1'b1; s_rd_addr <= t[CTX_LOG2-1:0];
                    pr_v <= 1'b1; pr_t <= t; pr_l <= (t == npos - 1);
                    t <= t + 1'b1;
                end
                if (pe_v[0] && pe_l3) st <= S_VST;
            end

            // ---- V pass
            S_VST: begin
                if (pos != 0) begin
                    ar_start <= 1'b1;
                    ar_base  <= kv_base + ({{(AW-7){1'b0}}, layer, 1'b1, g} << (CTX_LOG2 + 1));
                    ar_len   <= {{(31-CTX_LOG2){1'b0}}, pos, 1'b0};
                end
                acc_clr <= 1'b1;
                t <= 0; b <= 1'b0;
                s_rd_en <= 1'b1; s_rd_addr <= 0;           // p line for t = 0
                p_ok <= 1'b0;
                st <= S_VPASS;
            end
            S_VPASS: begin
                if (s_rd_en) p_ok <= 1'b1;                  // line valid next cycle
                if (beat_fire) begin
                    b <= ~b;
                    if (b) begin
                        t <= t + 1'b1;
                        p_ok <= 1'b0;
                        s_rd_en <= 1'b1; s_rd_addr <= t[CTX_LOG2-1:0] + 1'b1;
                    end
                end
                if (!more) begin cnt <= 8'd0; st <= S_VDRN; end
            end
            S_VDRN: begin                                   // let m1/m2 drain into accs
                cnt <= cnt + 8'd1;
                if (cnt == 8'd4) begin dv_h <= 3'd0; dv_i <= 6'd49; st <= S_RECIP; end
            end

            // ---- reciprocal per head: 2**48 / psum[h3]
            S_RECIP: begin
                if (dv_i == 6'd49) begin
                    dv_d <= psum[27*dv_h +: 27]; dv_rem <= 28'd0; dv_q <= 34'd0;
                    dv_i <= 6'd48;
                end else begin
                    dv_rem <= dv_ge ? (dv_sh - {1'b0, dv_d}) : dv_sh;
                    if (dv_i <= 6'd33) dv_q[dv_i] <= dv_ge;
                    if (dv_i == 6'd0) begin
                        R[dv_h] <= {dv_q[33:1], dv_ge};
                        if (dv_h == NH - 1) begin oi <= 9'd0; st <= S_OUT; end
                        else begin dv_h <= dv_h + 3'd1; dv_i <= 6'd49; end
                    end else dv_i <= dv_i - 6'd1;
                end
            end

            // ---- outputs: o = rsr(acc * R, 48 - sv), one per cycle, shift chain
            S_OUT: begin
                oprod <= $signed(acc_bus[47:0]) * $signed({1'b0, rsel});
                ov  <= 1'b1;
                oi1 <= oi;
                oi <= oi + 9'd1;
                if (oi == NH*64 - 1) st <= S_ODRN;
            end
            S_ODRN: st <= S_NEXT;              // last ov/write in flight
            S_NEXT: if (!vm_wr_en) begin
                if (g == 1'b0) begin
                    g <= 1'b1; cnt <= 8'd0;
                    for (h3 = 0; h3 < NH; h3 = h3 + 1) qamax[h3] <= 32'd0;
                    st <= S_QAMAX;
                end else begin
                    done <= 1'b1; st <= S_IDLE;
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
