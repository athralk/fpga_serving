// aline_buf.v
// Quantized activation buffer feeding the GEMV: 2**LAW lines x 2048 bits
// (128 x int16 per line = exactly one 128-weight DDR beat's worth of inputs).
// Written by norm_quant, read by gemv_engine at one line per cycle.
`default_nettype none

module aline_buf #(
    parameter LAW = 6
)(
    input  wire           clk,
    input  wire           wr_en,
    input  wire [LAW-1:0] wr_line,
    input  wire [2047:0]  wr_data,
    input  wire           rd_en,
    input  wire [LAW-1:0] rd_line,
    output reg  [2047:0]  rd_data
);
    reg [2047:0] m [0:(1<<LAW)-1];
    always @(posedge clk) begin
        if (wr_en) m[wr_line] <= wr_data;
    end
    always @(posedge clk) begin
        if (rd_en) rd_data <= m[rd_line];
    end
endmodule

`default_nettype wire
