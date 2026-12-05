// gemv_epilogue.v
// Everything that happens to a GEMV output row "for free" while the next rows
// are still streaming in (rows arrive >= 7 cycles apart):
//
//   y  = sat32( round( acc * M / 2**(sh_dyn - E) ) ) + bias      (Q.F)
//   mode STORE  : out[row] = y
//   mode QKV    : rows < rope_rows come in RoPE pairs (2i, 2i+1) = (x_i, x_{i+32})
//                 of each 64-dim head (packer permutes rows); rotate with cos/sin
//                 of pair index i and store both; other rows (V) stored as is
//   mode RESID  : x[row] += y                     (O-proj, down-proj)
//   mode SWIGLU : rows interleaved gate,up:  h[row/2] = silu(g) * u
//   mode ARGMAX : running argmax over raw acc (scale is a positive constant)
//                 -> logits are never stored
`default_nettype none

module gemv_epilogue #(
    parameter F = 16
)(
    input  wire          clk,
    input  wire          rst,

    input  wire          start,
    input  wire [2:0]    mode,
    input  wire [17:0]   M,
    input  wire signed [7:0] sh_dyn,
    input  wire signed [7:0] hdr_E,
    input  wire [9:0]    out_line,
    input  wire [10:0]   rope_rows,
    input  wire [511:0]  rope_cos,      // 32 x int16 Q1.15
    input  wire [511:0]  rope_sin,

    input  wire          i_valid,
    input  wire [19:0]   i_row,
    input  wire signed [63:0] i_acc,
    input  wire signed [31:0] i_bias,
    input  wire          i_last,

    output wire          vm_rd_en,
    output wire [9:0]    vm_rd_line,
    input  wire [255:0]  vm_rd_data,
    output reg           vm_wr_en,
    output reg  [9:0]    vm_wr_line,
    output reg  [7:0]    vm_wr_mask,
    output reg  [255:0]  vm_wr_data,

    output reg           am_valid,
    output reg  [19:0]   am_idx,
    output reg           done
);
    localparam signed [7:0] FSH = F;
    localparam M_STORE = 3'd0, M_QKV = 3'd1, M_RESID = 3'd2, M_SWIGLU = 3'd3, M_ARGMAX = 3'd4;

    // ---------------- E1: acc * M, argmax ----------------
    reg               v1, l1;
    reg  [19:0]       r1;
    reg  signed [31:0] b1;
    reg  signed [82:0] prod1;
    reg  signed [63:0] am_best;
    reg               am_any;

    always @(posedge clk) begin
        v1 <= i_valid && !rst && (mode != M_ARGMAX);
        l1 <= i_last; r1 <= i_row; b1 <= i_bias;
        prod1 <= i_acc * $signed({1'b0, M});

        am_valid <= 1'b0;
        if (rst || start) begin
            am_any <= 1'b0;
        end else if (i_valid && mode == M_ARGMAX) begin
            if (!am_any || (i_acc > am_best)) begin
                am_best <= i_acc; am_idx <= i_row; am_any <= 1'b1;
            end
            if (i_last) am_valid <= 1'b1;
        end
    end

    // ---------------- E2: shift/round/sat + bias ----------------
    wire signed [7:0]  sh_tot = sh_dyn - hdr_E;
    wire signed [31:0] ysh;
    rshift_round_sat #(.IN_W(83), .OUT_W(32)) u_sh (.x(prod1), .sh(sh_tot), .y(ysh));
    wire signed [32:0] yb = ysh + b1;
    wire signed [31:0] ybs = (yb > 33'sh0_7FFF_FFFF) ? 32'sh7FFF_FFFF :
                             (yb < -33'sh0_8000_0000) ? 32'sh8000_0000 : yb[31:0];

    reg               v2, l2;
    reg  [19:0]       r2;
    reg  signed [31:0] y2;
    always @(posedge clk) begin
        v2 <= v1 && !rst; l2 <= l1; r2 <= r1; y2 <= ybs;
    end
    // RESID: fetch x[row] during E2 so the line is valid in E3
    assign vm_rd_en   = v1 && (mode == M_RESID);
    assign vm_rd_line = out_line + r1[12:3];

    // ---------------- E3: mode-specific math ----------------
    wire is_rope = (mode == M_QKV) && (r2 < {9'd0, rope_rows});
    wire [4:0] pi = r2[5:1];                               // pair index within head
    wire signed [15:0] c_i = rope_cos[16*pi +: 16];
    wire signed [15:0] s_i = rope_sin[16*pi +: 16];

    reg  signed [31:0] hold_a;                             // rope: x_i ; swiglu: g
    reg  signed [31:0] s1;                                 // silu(g) = g*sigma(g)
    wire [16:0] sig_y; wire sig_v;
    sigmoid_unit #(.F(F)) u_sig (.clk(clk), .in_valid(v2 && mode == M_SWIGLU && !r2[0]),
                                 .x(y2), .out_valid(sig_v), .y(sig_y));
    wire signed [49:0] gs = hold_a * $signed({1'b0, sig_y});

    reg               v3, l3;
    reg  [2:0]        k3;          // 0 none, 1 single-lane y, 2 rope pair, 3 swiglu, 4 resid
    reg  [19:0]       r3;
    reg  signed [31:0] y3;
    reg  signed [47:0] ac3, bs3, bc3, as3;
    reg  signed [63:0] h3;
    reg  signed [32:0] rs3;

    always @(posedge clk) begin
        if (sig_v) s1 <= (gs + 50'sd32768) >>> 16;   // |g*sig| <= |g|, fits 32b

        v3 <= v2 && !rst; l3 <= l2; r3 <= r2; y3 <= y2;
        k3 <= 3'd0;
        if (v2) begin
            case (mode)
            M_STORE: k3 <= 3'd1;
            M_QKV: begin
                if (!is_rope) k3 <= 3'd1;
                else if (!r2[0]) hold_a <= y2;
                else begin
                    ac3 <= hold_a * c_i; bs3 <= y2 * s_i;
                    bc3 <= y2 * c_i;     as3 <= hold_a * s_i;
                    k3 <= 3'd2;
                end
            end
            M_RESID: begin
                rs3 <= $signed(vm_rd_data[32*r2[2:0] +: 32]) + y2;
                k3 <= 3'd4;
            end
            M_SWIGLU: begin
                if (!r2[0]) hold_a <= y2;
                else begin h3 <= s1 * y2; k3 <= 3'd3; end
            end
            default: ;
            endcase
        end
    end

    // ---------------- E4: round/sat + write ----------------
    wire signed [31:0] rope0, rope1, hsw;
    rshift_round_sat #(.IN_W(49), .OUT_W(32)) u_r0 (.x({ac3[47], ac3} - {bs3[47], bs3}), .sh(8'sd15), .y(rope0));
    rshift_round_sat #(.IN_W(49), .OUT_W(32)) u_r1 (.x({bc3[47], bc3} + {as3[47], as3}), .sh(8'sd15), .y(rope1));
    rshift_round_sat #(.IN_W(64), .OUT_W(32)) u_h  (.x(h3), .sh(FSH), .y(hsw));
    wire signed [31:0] rsat = (rs3 > 33'sh0_7FFF_FFFF) ? 32'sh7FFF_FFFF :
                              (rs3 < -33'sh0_8000_0000) ? 32'sh8000_0000 : rs3[31:0];

    always @(posedge clk) begin
        vm_wr_en <= 1'b0;
        done     <= 1'b0;
        if (!rst && v3) begin
            case (k3)
            3'd1: begin   // single lane at row
                vm_wr_en <= 1'b1; vm_wr_line <= out_line + r3[12:3];
                vm_wr_mask <= 8'd1 << r3[2:0];
                vm_wr_data <= {8{y3}};
            end
            3'd2: begin   // rope pair at (row-1, row)
                vm_wr_en <= 1'b1; vm_wr_line <= out_line + r3[12:3];
                vm_wr_mask <= 8'd3 << {r3[2:1], 1'b0};
                vm_wr_data <= {4{rope1, rope0}};
            end
            3'd3: begin   // swiglu: element row/2
                vm_wr_en <= 1'b1; vm_wr_line <= out_line + r3[13:4];
                vm_wr_mask <= 8'd1 << r3[3:1];
                vm_wr_data <= {8{hsw}};
            end
            3'd4: begin
                vm_wr_en <= 1'b1; vm_wr_line <= out_line + r3[12:3];
                vm_wr_mask <= 8'd1 << r3[2:0];
                vm_wr_data <= {8{rsat}};
            end
            default: ;
            endcase
            if (l3) done <= 1'b1;
        end
    end
endmodule

`default_nettype wire
