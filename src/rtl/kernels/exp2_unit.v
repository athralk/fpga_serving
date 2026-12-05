// exp2_unit.v
// p = 2**x for x <= 0 given in Q.16 (int32), result Q1.15 unsigned 16 bits
// (32768 == 1.0). Used for softmax (scores are pre-multiplied by log2(e)).
//   n  = -(x >>> 16)          (integer part, >= 0)
//   fp = x[15:0]              (fraction in [0,1))
//   ROM[fp[15:6]] = {delta[9:0], base[16:0]},  base = round(2**(i/1024) * 2**15)
//   E  = base + ((delta * fp[5:0] + 32) >> 6)
//   p  = (n >= 16) ? 0 : (n == 0 ? E : (E + 2**(n-1)) >> n)
// Fully pipelined, latency 3.
`default_nettype none

module exp2_unit (
    input  wire               clk,
    input  wire               in_valid,
    input  wire signed [31:0] x,
    output reg                out_valid,
    output reg  [15:0]        p
);
    wire signed [15:0] ip = x[31:16];          // floor(x)
    wire        [16:0] n  = -{ip[15], ip};     // >= 0 for x <= 0

    wire [26:0] rom_q;
    rom_exp2 u_rom (.clk(clk), .addr(x[15:6]), .data(rom_q));

    reg        v1, v2;
    reg        z1, z2;
    reg [3:0]  n1, n2;
    reg [5:0]  fr1;
    reg [16:0] e2;

    always @(posedge clk) begin
        v1  <= in_valid;
        z1  <= (n >= 17'd16);               // caller guarantees x <= 0
        n1  <= n[3:0];
        fr1 <= x[5:0];

        v2 <= v1; z2 <= z1; n2 <= n1;
        e2 <= rom_q[16:0] + ((rom_q[26:17] * fr1 + 16'd32) >> 6);

        out_valid <= v2;
        if (z2)              p <= 16'd0;
        else if (n2 == 4'd0) p <= e2[15:0];
        else                 p <= (e2 + (17'd1 << (n2 - 4'd1))) >> n2;
    end
endmodule

`default_nettype wire
