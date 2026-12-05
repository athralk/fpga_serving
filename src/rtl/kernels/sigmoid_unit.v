// sigmoid_unit.v
// sigma(x) for x in Q.F (int32) -> Q0.16 unsigned (17 bits, 65536 == 1.0).
// Table over [-16, 16) with step 1/64 (2048 entries) + linear interpolation:
//   idx  = (x >>> (F-6)) + 1024,  fr = x[F-7:0]
//   ROM[idx] = {delta[9:0], base[16:0]}
//   y    = base + ((delta * fr + 2**(F-7)) >> (F-6))
//   x >= 16 -> 65536 ; x < -16 -> 0     (error < 1.2e-7)
// Fully pipelined, latency 3.
`default_nettype none

module sigmoid_unit #(
    parameter F = 16                // must be >= 7
)(
    input  wire              clk,
    input  wire              in_valid,
    input  wire signed [31:0] x,
    output reg               out_valid,
    output reg  [16:0]       y
);
    localparam FB = F - 6;

    wire signed [31:0] xs   = x >>> FB;
    wire        [10:0] idx  = xs[10:0] + 11'd1024;
    wire hi = (x >= $signed(32'sd16 <<< F));
    wire lo = (x <  $signed(-(32'sd16 <<< F)));

    wire [26:0] rom_q;
    rom_sigmoid u_rom (.clk(clk), .addr(idx), .data(rom_q));

    reg          v1, v2;
    reg          hi1, lo1, hi2, lo2;
    reg [FB-1:0] fr1;
    reg [16:0]   base2;
    reg [FB+9:0] t2;

    always @(posedge clk) begin
        v1 <= in_valid; hi1 <= hi; lo1 <= lo; fr1 <= x[FB-1:0];

        v2 <= v1; hi2 <= hi1; lo2 <= lo1;
        base2 <= rom_q[16:0];
        t2    <= rom_q[26:17] * fr1;

        out_valid <= v2;
        if (hi2)      y <= 17'd65536;
        else if (lo2) y <= 17'd0;
        else          y <= base2 + ((t2 + (1 << (FB-1))) >> FB);
    end
endmodule

`default_nettype wire
