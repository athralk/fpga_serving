// kv_pack.v
// After the QKV GEMV: convert this token's K (2 heads x 64) and V (2 x 64)
// from int32 Q.F to int16 cache format (static per-layer shifts sk/sv from the
// QKV header), keep them on chip for attention (kv_cur) and append them to the
// DDR KV cache (8 beats).
//
// kv_cur layout (4096 bits = 8 beats of 512):
//   beat 0,1: K head0 dims 0-31, 32-63    beat 2,3: K head1
//   beat 4,5: V head0                     beat 6,7: V head1
// (K dims are in the RoPE-pair permuted order; q uses the same order, so q.k
//  is unchanged.)
// DDR address of (layer, kv, h, pos, b):
//   kv_base + ((((layer*2 + kv)*2 + h) << CTX_LOG2) + pos)*2 + b
`default_nettype none

module kv_pack #(
    parameter AW       = 26,
    parameter CTX_LOG2 = 11
)(
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    input  wire [9:0]    k_line,          // first line of K in vecmem (V follows)
    input  wire [4:0]    layer,
    input  wire [CTX_LOG2-1:0] pos,
    input  wire signed [7:0] sk,
    input  wire signed [7:0] sv,
    input  wire [AW-1:0] kv_base,
    output reg           done,

    output reg           vm_rd_en,
    output reg  [9:0]    vm_rd_line,
    input  wire [255:0]  vm_rd_data,

    output reg  [4095:0] kv_cur,

    output reg           w_valid,
    input  wire          w_ready,
    output reg  [AW-1:0] w_addr,
    output reg  [511:0]  w_data
);
    localparam S_IDLE = 2'd0, S_READ = 2'd1, S_WRITE = 2'd2;
    reg [1:0] st;
    reg [5:0] rd_cnt, pk_cnt;
    reg       v1, kv1, kvi;
    reg [3:0] wb;

    // quantize the 8 lanes of the line read last cycle
    wire [127:0] q8;
    genvar l;
    generate
        for (l = 0; l < 8; l = l + 1) begin : g_lane
            wire signed [15:0] qv;
            rshift_round_sat #(.IN_W(32), .OUT_W(16)) u_q (
                .x(vm_rd_data[32*l +: 32]), .sh(kv1 ? sv : sk), .y(qv));
            assign q8[16*l +: 16] = qv;
        end
    endgenerate

    // address of beat wb (kv = wb[2], h = wb[1], b = wb[0])
    wire [AW-1:0] slot = {{(AW-7){1'b0}}, layer, wb[2], wb[1]};
    wire [AW-1:0] addr_c = kv_base + (((slot << CTX_LOG2) + {{(AW-CTX_LOG2){1'b0}}, pos}) << 1) + wb[0];

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE; done <= 1'b0; vm_rd_en <= 1'b0; v1 <= 1'b0; w_valid <= 1'b0;
        end else begin
            done <= 1'b0;
            vm_rd_en <= 1'b0;
            v1 <= vm_rd_en;
            kv1 <= kvi;
            if (v1) begin
                kv_cur <= {q8, kv_cur[4095:128]};
                pk_cnt <= pk_cnt + 6'd1;
            end
            case (st)
            S_IDLE: if (start) begin
                rd_cnt <= 6'd0; pk_cnt <= 6'd0; st <= S_READ;
            end
            S_READ: begin
                if (rd_cnt != 6'd32) begin
                    vm_rd_en   <= 1'b1;
                    vm_rd_line <= k_line + {4'd0, rd_cnt};
                    kvi        <= rd_cnt[4];          // lines 16..31 are V
                    rd_cnt     <= rd_cnt + 6'd1;
                end else if (pk_cnt == 6'd32) begin
                    wb <= 4'd0; st <= S_WRITE;
                end
            end
            S_WRITE: begin
                if (w_valid && w_ready) w_valid <= 1'b0;
                if ((!w_valid || w_ready) && wb != 4'd8) begin
                    w_valid <= 1'b1;
                    w_addr  <= addr_c;
                    w_data  <= kv_cur[512*wb[2:0] +: 512];
                    wb      <= wb + 4'd1;
                end
                if (wb == 4'd8 && (!w_valid || w_ready)) begin
                    w_valid <= 1'b0;
                    done <= 1'b1;
                    st <= S_IDLE;
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
