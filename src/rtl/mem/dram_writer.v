// dram_writer.v
// Write master for a LiteDRAM native port. Takes (addr, data) beats from a
// valid/ready stream; issues cmd(we=1) then the wdata beat. Only used for KV
// cache appends (8 beats per layer per token), so 1 beat / ~3 cycles is plenty.
`default_nettype none

module dram_writer #(
    parameter AW = 26,
    parameter DW = 512
)(
    input  wire            clk,
    input  wire            rst,

    input  wire            in_valid,
    output wire            in_ready,
    input  wire [AW-1:0]   in_addr,
    input  wire [DW-1:0]   in_data,

    output reg             cmd_valid,
    input  wire            cmd_ready,
    output reg  [AW-1:0]   cmd_addr,
    output reg             wdata_valid,
    input  wire            wdata_ready,
    output reg  [DW-1:0]   wdata_data,
    output wire [DW/8-1:0] wdata_we,

    output wire            idle
);
    localparam S_IDLE = 2'd0, S_CMD = 2'd1, S_DATA = 2'd2;
    reg [1:0] st;

    assign in_ready = (st == S_IDLE);
    assign wdata_we = {(DW/8){1'b1}};
    assign idle     = (st == S_IDLE);

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE;
            cmd_valid <= 1'b0;
            wdata_valid <= 1'b0;
        end else begin
            case (st)
            S_IDLE: if (in_valid) begin
                cmd_addr   <= in_addr;
                wdata_data <= in_data;
                cmd_valid  <= 1'b1;
                st <= S_CMD;
            end
            S_CMD: if (cmd_ready) begin
                cmd_valid   <= 1'b0;
                wdata_valid <= 1'b1;
                st <= S_DATA;
            end
            S_DATA: if (wdata_ready) begin
                wdata_valid <= 1'b0;
                st <= S_IDLE;
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
