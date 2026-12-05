// rsqrt_unit.v
// rsqrt(S) ~= rm * 2**-re for unsigned S (sum of squares, < 2**48).
//   p   = msb(S), e2 = p & ~1             -> S = m * 2**e2, m in [1,4)
//   mq  = S scaled to Q.16 (18 bits)      -> mq in [2**16, 2**18)
//   y0  = ROM[(mq >> 10) - 64]            (Q.17, 192 entries)
//   one Newton step: y1 = y0 * (3 - m*y0^2) / 2
//   rm  = y1 (Q.17, 18 bits), re = 17 + e2/2
// Sequential, ~7 cycles; called 3x per layer.
`default_nettype none

module rsqrt_unit (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    input  wire [47:0] S,
    output reg         done,
    output reg  [17:0] rm,
    output reg  [7:0]  re
);
    reg [2:0]  st;
    reg [47:0] s_r;
    reg [5:0]  e2;
    reg [17:0] mq;
    reg [35:0] y0sq;
    reg [17:0] t;

    wire [17:0] y0;
    rom_rsqrt u_rom (.clk(clk), .addr(mq[17:10] - 8'd64), .data(y0));

    integer i;
    reg [5:0] p;
    always @* begin
        p = 6'd0;
        for (i = 0; i < 48; i = i + 1)
            if (s_r[i]) p = i;
    end

    wire [53:0] mprod = mq * y0sq;
    wire [18:0] three_minus_t = (19'd3 << 17) - {1'b0, t};
    wire [36:0] y1prod = y0 * three_minus_t;

    always @(posedge clk) begin
        if (rst) begin
            st <= 3'd0; done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (st)
            3'd0: if (start) begin
                s_r <= (S == 48'd0) ? 48'd1 : S;
                st <= 3'd1;
            end
            3'd1: begin
                e2 <= {p[5:1], 1'b0};
                if ({p[5:1], 1'b0} >= 6'd16) mq <= s_r >> ({p[5:1], 1'b0} - 6'd16);
                else                         mq <= s_r << (6'd16 - {p[5:1], 1'b0});
                st <= 3'd2;
            end
            3'd2: st <= 3'd3;                       // ROM read latency
            3'd3: begin y0sq <= y0 * y0; st <= 3'd4; end
            3'd4: begin t <= mprod[50:33]; st <= 3'd5; end
            3'd5: begin
                rm <= y1prod[35:18];
                re <= 8'd17 + {3'd0, e2[5:1]};
                done <= 1'b1;
                st <= 3'd0;
            end
            default: st <= 3'd0;
            endcase
        end
    end
endmodule

`default_nettype wire
