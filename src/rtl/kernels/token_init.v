// token_init.v
// Start of a token:
//   1. gather embedding row `tok` (int16, 28 beats) from DDR -> x (Q.F) in vecmem
//      x = rsr(e, -emb_shift)   i.e. e * 2**emb_shift with rounding/sat
//   2. fetch the RoPE row for `pos` (beat 0: cos[0..31], beat 1: sin[0..31], Q1.15)
`default_nettype none

module token_init #(
    parameter AW       = 26,
    parameter CTX_LOG2 = 11
)(
    input  wire          clk,
    input  wire          rst,
    input  wire          start,
    input  wire [17:0]   tok,
    input  wire [CTX_LOG2-1:0] pos,
    input  wire signed [7:0] emb_shift,
    input  wire [AW-1:0] emb_base,
    input  wire [AW-1:0] rope_base,
    input  wire [9:0]    x_line,
    output reg           done,

    output reg           ar_start,
    output reg  [AW-1:0] ar_base,
    output reg  [31:0]   ar_len,
    input  wire          ar_valid,
    output wire          ar_ready,
    input  wire [511:0]  ar_data,

    output reg           vm_wr_en,
    output reg  [9:0]    vm_wr_line,
    output wire [7:0]    vm_wr_mask,
    output reg  [255:0]  vm_wr_data,

    output reg  [511:0]  rope_cos,
    output reg  [511:0]  rope_sin
);
    localparam S_IDLE = 3'd0, S_EMB = 3'd1, S_SPLIT = 3'd2, S_ROPE = 3'd3, S_ROPE2 = 3'd4;
    reg [2:0]   st;
    reg [4:0]   beat;
    reg [1:0]   part;
    reg [511:0] bufd;
    reg [9:0]   line;

    assign vm_wr_mask = 8'hFF;
    assign ar_ready   = (st == S_EMB) || (st == S_ROPE) || (st == S_ROPE2);

    // tok * 28 = tok*16 + tok*8 + tok*4
    wire [AW-1:0] tokw = {{(AW-18){1'b0}}, tok};
    wire [AW-1:0] emb_addr = emb_base + (tokw << 4) + (tokw << 3) + (tokw << 2);

    wire signed [7:0] nsh = -emb_shift;
    wire [255:0] xs;
    genvar l;
    generate
        for (l = 0; l < 8; l = l + 1) begin : g_lane
            wire signed [31:0] xv;
            rshift_round_sat #(.IN_W(16), .OUT_W(32)) u_x (
                .x(bufd[128*part + 16*l +: 16]), .sh(nsh), .y(xv));
            assign xs[32*l +: 32] = xv;
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE; done <= 1'b0; ar_start <= 1'b0; vm_wr_en <= 1'b0;
        end else begin
            done <= 1'b0; ar_start <= 1'b0; vm_wr_en <= 1'b0;
            case (st)
            S_IDLE: if (start) begin
                ar_start <= 1'b1; ar_base <= emb_addr; ar_len <= 32'd28;
                beat <= 5'd0; line <= x_line;
                st <= S_EMB;
            end
            S_EMB: if (ar_valid) begin
                bufd <= ar_data; part <= 2'd0;
                st <= S_SPLIT;
            end
            S_SPLIT: begin            // 32 int16 -> 4 lines of 8 x int32
                vm_wr_en <= 1'b1; vm_wr_line <= line; vm_wr_data <= xs;
                line <= line + 10'd1;
                part <= part + 2'd1;
                if (part == 2'd3) begin
                    beat <= beat + 5'd1;
                    if (beat == 5'd27) begin
                        ar_start <= 1'b1;
                        ar_base  <= rope_base + {{(AW-CTX_LOG2-1){1'b0}}, pos, 1'b0};
                        ar_len   <= 32'd2;
                        st <= S_ROPE;
                    end else st <= S_EMB;
                end
            end
            S_ROPE: if (ar_valid) begin rope_cos <= ar_data; st <= S_ROPE2; end
            S_ROPE2: if (ar_valid) begin rope_sin <= ar_data; done <= 1'b1; st <= S_IDLE; end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
