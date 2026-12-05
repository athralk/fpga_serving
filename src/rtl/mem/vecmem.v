// vecmem.v
// On-chip activation memory: 8 banks x 2**LAW words x int32 (Q.F fixed point).
// One "line" = 8 consecutive elements (element e lives in bank e%8, line e/8).
//   read : whole line, 1-cycle latency (registered BRAM output)
//   write: line with per-lane mask (1..8 lanes per cycle)
// An absmax tracker watches every write (2-cycle pipeline) so the producer of
// a vector also produces its block-float exponent for free.
//
// Region map (lines), see llm_core.v:
//   X   (residual, 896)   : 0   .. 111
//   QKV (1152)            : 128 .. 271
//   O   (attn out, 896)   : 288 .. 399
//   H   (ffn, 4864)       : 416 .. 1023
`default_nettype none

module vecmem #(
    parameter LAW = 10
)(
    input  wire           clk,

    input  wire           rd_en,
    input  wire [LAW-1:0] rd_line,
    output wire [255:0]   rd_data,

    input  wire           wr_en,
    input  wire [LAW-1:0] wr_line,
    input  wire [7:0]     wr_mask,
    input  wire [255:0]   wr_data,

    input  wire           amax_clr,
    output reg  [31:0]    amax
);
    `include "llm_funcs.vh"

    genvar b;
    generate
        for (b = 0; b < 8; b = b + 1) begin : g_bank
            reg [31:0] m [0:(1<<LAW)-1];
            reg [31:0] q;
            always @(posedge clk) begin
                if (wr_en && wr_mask[b]) m[wr_line] <= wr_data[32*b +: 32];
            end
            always @(posedge clk) begin
                if (rd_en) q <= m[rd_line];
            end
            assign rd_data[32*b +: 32] = q;
        end
    endgenerate

    // absmax tracker
    reg [31:0] la [0:7];
    integer i;
    reg [31:0] m01, m23, m45, m67, m03, m47, m07;
    always @(posedge clk) begin
        for (i = 0; i < 8; i = i + 1)
            la[i] <= (wr_en && wr_mask[i] && !amax_clr) ? abs32(wr_data[32*i +: 32]) : 32'd0;
    end
    always @* begin
        m01 = (la[0] > la[1]) ? la[0] : la[1];
        m23 = (la[2] > la[3]) ? la[2] : la[3];
        m45 = (la[4] > la[5]) ? la[4] : la[5];
        m67 = (la[6] > la[7]) ? la[6] : la[7];
        m03 = (m01 > m23) ? m01 : m23;
        m47 = (m45 > m67) ? m45 : m67;
        m07 = (m03 > m47) ? m03 : m47;
    end
    always @(posedge clk) begin
        if (amax_clr) amax <= 32'd0;
        else if (m07 > amax) amax <= m07;
    end
endmodule

`default_nettype wire
