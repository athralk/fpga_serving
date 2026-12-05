// rshift_round_sat.v
// Combinational: y = saturate_OUT_W( round_half_up( x / 2**sh ) )
//   sh >  0 : arithmetic right shift with round-half-up: (x + 2**(sh-1)) >>> sh
//   sh == 0 : x
//   sh <  0 : x <<< -sh
// This is THE rounding primitive of the design; golden model mirrors it exactly:
//   def rsr(x, sh, out_w): v = x << -sh if sh < 0 else (x + (1 << (sh-1))) >> sh if sh > 0 else x
//                          return clip(v, -2**(out_w-1), 2**(out_w-1)-1)
`default_nettype none

module rshift_round_sat #(
    parameter IN_W  = 64,
    parameter OUT_W = 32
)(
    input  wire signed [IN_W-1:0]  x,
    input  wire signed [7:0]       sh,
    output reg  signed [OUT_W-1:0] y
);
    localparam EW = IN_W + 34;   // headroom for left shifts up to 32 and rounding

    wire signed [EW-1:0] MAXV = {{(EW-OUT_W+1){1'b0}}, {(OUT_W-1){1'b1}}};
    wire signed [EW-1:0] MINV = {{(EW-OUT_W+1){1'b1}}, {(OUT_W-1){1'b0}}};
    wire        [EW-1:0] ONE  = {{(EW-1){1'b0}}, 1'b1};

    reg signed [EW-1:0] xe, t;
    reg        [7:0]    amt;

    always @* begin
        xe = {{(EW-IN_W){x[IN_W-1]}}, x};
        if (sh[7]) begin
            amt = (~sh) + 8'd1;
            t   = (amt > 8'd32) ? (xe <<< 32) : (xe <<< amt);
        end else if (sh == 8'sd0) begin
            amt = 8'd0;
            t   = xe;
        end else begin
            amt = sh;
            t   = (xe + $signed(ONE << (amt - 8'd1))) >>> amt;
        end
        if (t > MAXV)      y = MAXV[OUT_W-1:0];
        else if (t < MINV) y = MINV[OUT_W-1:0];
        else               y = t[OUT_W-1:0];
    end
endmodule

`default_nettype wire
