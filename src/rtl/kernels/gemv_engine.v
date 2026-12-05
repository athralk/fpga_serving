// gemv_engine.v
// The core matvec engine: consumes one 512-bit weight beat per cycle straight
// from the DDR stream against INT16 activations. Compute is sized exactly to
// the DDR rate -- this circuit IS the roofline.
// Weight width is chosen per matrix by the header (same bitstream runs both):
//   INT4 : 128 weights / beat, group = 128 inputs, 7 beats per 896-row
//   INT8 :  64 weights / beat, group =  64 inputs, 14 beats per 896-row
//
// Matrix stream format (see docs/spec.md):
//   beat 0          : header
//                       [7:0]   magic 8'hA5
//                       [63:32] n_rows
//                       [71:64] beats_per_row (row length / weights-per-beat)
//                       [79:72] E  (signed) matrix exponent: real scale = mant*2**(15-sh)*2**E
//                       [87:80] n_bias_beats (16 x int32 Q.F per beat)
//                       [95:88] sk, [103:96] sv (signed) KV-cache shifts (QKV only)
//                       [111:104] matrix id (debug)
//                       [119:112] weight bits: 8 -> INT8, anything else -> INT4
//   n_bias_beats    : bias, row j at beat j/16, lane j%16
//   body            : [S][W x 32][S][W x 32]...   (last block may be short)
//                     S = 32 x 16-bit group scales {sh[15:12], mant[11:0]}
//                     W = INT4: 128 x int4, element i at bits [4i+3:4i]
//                         INT8:  64 x int8, element i at bits [8i+7:8i]
//                     group = one W beat (128 or 64 inputs of one row)
// Activation lines hold 128 inputs; in INT8 mode beat k uses line k/2, half k%2.
//
// Per row j:  acc = sum_beats ( (sum_i w*a) * mant ) << (15 - sh)   (exact, 64b)
// Rows stream out with their bias; gemv_epilogue applies the output scale.
`default_nettype none

module gemv_engine (
    input  wire          clk,
    input  wire          rst,

    input  wire          start,
    output wire          busy,
    output reg           done,
    output reg           err_magic,

    input  wire          s_valid,
    output wire          s_ready,
    input  wire [511:0]  s_data,

    output wire          a_rd_en,
    output wire [5:0]    a_rd_line,
    input  wire [2047:0] a_rd_data,

    output reg  signed [7:0] hdr_E,
    output reg  signed [7:0] hdr_sk,
    output reg  signed [7:0] hdr_sv,
    output reg  [7:0]    hdr_id,

    output reg           o_valid,
    output reg  [19:0]   o_row,
    output reg  signed [63:0] o_acc,
    output reg  signed [31:0] o_bias,
    output reg           o_last
);
    localparam P_IDLE = 3'd0, P_HDR = 3'd1, P_BIAS = 3'd2, P_BODY = 3'd3, P_DRAIN = 3'd4;
    localparam TW = 31;   // adder tree width: 24b products (int8 x int16) + 7 levels

    reg [2:0]  phase;
    reg [31:0] n_rows;
    reg [7:0]  bpr;
    reg [7:0]  nbias;
    reg [7:0]  bias_cnt;
    reg [5:0]  blk;          // 0 = expect scale beat, 1..32 = weight beat
    reg [7:0]  bir;          // beat in row
    reg [19:0] row;
    reg [511:0] scale_r;
    reg        w8;           // INT8 mode for the current matrix

    assign busy    = (phase != P_IDLE);
    assign s_ready = (phase == P_HDR) || (phase == P_BIAS) || (phase == P_BODY);

    wire acc_beat   = s_valid && s_ready;
    wire is_scale   = (phase == P_BODY) && (blk == 6'd0);
    wire w_fire     = acc_beat && (phase == P_BODY) && !is_scale;
    wire row_first  = (bir == 8'd0);
    wire row_last   = (bir == bpr - 8'd1);
    wire mat_last   = row_last && (row == n_rows[19:0] - 20'd1);

    assign a_rd_en   = w_fire;
    assign a_rd_line = w8 ? bir[6:1] : bir[5:0];

    // ---------------- bias memory ----------------
    reg [511:0] bmem [0:127];
    reg [511:0] bq;
    always @(posedge clk) begin
        if (acc_beat && phase == P_BIAS) bmem[bias_cnt[6:0]] <= s_data;
    end
    always @(posedge clk) begin
        if (w_fire) bq <= bmem[row[10:4]];
    end

    // ---------------- control ----------------
    always @(posedge clk) begin
        if (rst) begin
            phase <= P_IDLE; done <= 1'b0; err_magic <= 1'b0;
        end else begin
            done <= 1'b0;
            case (phase)
            P_IDLE: if (start) phase <= P_HDR;
            P_HDR: if (acc_beat) begin
                if (s_data[7:0] != 8'hA5) err_magic <= 1'b1;
                n_rows   <= s_data[63:32];
                bpr      <= s_data[71:64];
                hdr_E    <= s_data[79:72];
                nbias    <= s_data[87:80];
                hdr_sk   <= s_data[95:88];
                hdr_sv   <= s_data[103:96];
                hdr_id   <= s_data[111:104];
                w8       <= (s_data[119:112] == 8'd8);
                bias_cnt <= 8'd0;
                blk <= 6'd0; bir <= 8'd0; row <= 20'd0;
                phase <= (s_data[87:80] != 8'd0) ? P_BIAS : P_BODY;
            end
            P_BIAS: if (acc_beat) begin
                bias_cnt <= bias_cnt + 8'd1;
                if (bias_cnt == nbias - 8'd1) phase <= P_BODY;
            end
            P_BODY: if (acc_beat) begin
                if (is_scale) begin
                    scale_r <= s_data;
                    blk <= 6'd1;
                end else begin
                    blk <= (blk == 6'd32) ? 6'd0 : blk + 6'd1;
                    if (row_last) begin bir <= 8'd0; row <= row + 20'd1; end
                    else bir <= bir + 8'd1;
                    if (mat_last) phase <= P_DRAIN;
                end
            end
            P_DRAIN: if (o_valid && o_last) begin
                phase <= P_IDLE;
                done  <= 1'b1;
            end
            default: phase <= P_IDLE;
            endcase
        end
    end

    // ---------------- datapath ----------------
    // s0: beat registers
    reg         v0, f0, l0, ml0, h0;
    reg [19:0]  r0;
    reg [15:0]  sc0;
    reg [511:0] w0;
    always @(posedge clk) begin
        v0 <= w_fire && !rst;
        if (w_fire) begin
            w0  <= s_data;
            sc0 <= scale_r[16*(blk-6'd1) +: 16];
            f0  <= row_first; l0 <= row_last; ml0 <= mat_last; r0 <= row;
            h0  <= w8 & bir[0];                 // INT8: which half of the activation line
        end
    end

    // s1: 128 product lanes (int8 x int16; INT4 weights are sign-extended,
    // INT8 uses lanes 0..63 against one half of the activation line)
    reg [128*TW-1:0] p1;
    reg v1, f1, l1, ml1; reg [19:0] r1; reg [15:0] sc1; reg signed [31:0] b1;
    reg  [128*8-1:0]  wl;     // per-lane weight (int8)
    reg  [128*16-1:0] al;     // per-lane activation (int16)
    integer i, j, k;
    always @* begin
        for (k = 0; k < 128; k = k + 1) begin
            if (w8) begin
                wl[8*k +: 8]   = (k < 64) ? w0[8*k +: 8] : 8'd0;
                al[16*k +: 16] = (k < 64) ? a_rd_data[1024*h0 + 16*k +: 16] : 16'd0;
            end else begin
                wl[8*k +: 8]   = {{4{w0[4*k+3]}}, w0[4*k +: 4]};
                al[16*k +: 16] = a_rd_data[16*k +: 16];
            end
        end
    end
    always @(posedge clk) begin
        for (i = 0; i < 128; i = i + 1)
            p1[TW*i +: TW] <= $signed(wl[8*i +: 8]) * $signed(al[16*i +: 16]);
        v1 <= v0 && !rst; f1 <= f0; l1 <= l0; ml1 <= ml0; r1 <= r0; sc1 <= sc0;
        b1 <= (nbias == 8'd0) ? 32'sd0 : bq[32*r0[3:0] +: 32];
    end

    // s2..s4: adder tree 128 -> 32 -> 8 -> 1
    reg [32*TW-1:0] t2;
    reg [8*TW-1:0]  t3;
    reg signed [TW-1:0] t4;
    reg v2, f2, l2, ml2, v3, f3, l3, ml3, v4, f4, l4, ml4;
    reg [19:0] r2, r3, r4; reg [15:0] sc2, sc3, sc4; reg signed [31:0] b2, b3, b4;
    always @(posedge clk) begin
        for (j = 0; j < 32; j = j + 1)
            t2[TW*j +: TW] <= $signed(p1[TW*(4*j)   +: TW]) + $signed(p1[TW*(4*j+1) +: TW])
                            + $signed(p1[TW*(4*j+2) +: TW]) + $signed(p1[TW*(4*j+3) +: TW]);
        for (j = 0; j < 8; j = j + 1)
            t3[TW*j +: TW] <= $signed(t2[TW*(4*j)   +: TW]) + $signed(t2[TW*(4*j+1) +: TW])
                            + $signed(t2[TW*(4*j+2) +: TW]) + $signed(t2[TW*(4*j+3) +: TW]);
        t4 <= $signed(t3[TW*0 +: TW]) + $signed(t3[TW*1 +: TW]) + $signed(t3[TW*2 +: TW])
            + $signed(t3[TW*3 +: TW]) + $signed(t3[TW*4 +: TW]) + $signed(t3[TW*5 +: TW])
            + $signed(t3[TW*6 +: TW]) + $signed(t3[TW*7 +: TW]);
        v2 <= v1 && !rst; f2 <= f1; l2 <= l1; ml2 <= ml1; r2 <= r1; sc2 <= sc1; b2 <= b1;
        v3 <= v2 && !rst; f3 <= f2; l3 <= l2; ml3 <= ml2; r3 <= r2; sc3 <= sc2; b3 <= b2;
        v4 <= v3 && !rst; f4 <= f3; l4 <= l3; ml4 <= ml3; r4 <= r3; sc4 <= sc3; b4 <= b3;
    end

    // s5: group scale mantissa
    reg signed [43:0] m5;
    reg [3:0] sh5;
    reg v5, f5, l5, ml5; reg [19:0] r5; reg signed [31:0] b5;
    always @(posedge clk) begin
        m5  <= t4 * $signed({1'b0, sc4[11:0]});
        sh5 <= sc4[15:12];
        v5 <= v4 && !rst; f5 <= f4; l5 <= l4; ml5 <= ml4; r5 <= r4; b5 <= b4;
    end

    // s6: shift + accumulate across the row's beats
    reg  signed [63:0] acc;
    wire signed [63:0] term  = {{20{m5[43]}}, m5} <<< (4'd15 - sh5);
    wire signed [63:0] acc_n = f5 ? term : acc + term;
    always @(posedge clk) begin
        o_valid <= 1'b0;
        if (rst) begin
            o_last <= 1'b0;
        end else if (v5) begin
            acc <= acc_n;
            if (l5) begin
                o_valid <= 1'b1;
                o_acc   <= acc_n;
                o_row   <= r5;
                o_bias  <= b5;
                o_last  <= ml5;
            end
        end
    end
endmodule

`default_nettype wire
