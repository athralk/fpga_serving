// dram_reader.v
// Read master for a LiteDRAM native port (512-bit). Reads beats
// [base, base+len) in order into a FWFT FIFO. Credit-based: never has more
// beats outstanding than the FIFO can hold, so rdata is always accepted.
//
// CYCLIC=1 : wraps to base forever (the weight stream; prefetches across tokens).
// CYCLIC=0 : one-shot (embedding rows, rope table, KV cache).
// A start while busy drains in-flight reads, flushes the FIFO and restarts.
`default_nettype none

module dram_reader #(
    parameter AW      = 26,     // DRAM word address width (512-bit words)
    parameter DW      = 512,
    parameter FIFO_AW = 6,
    parameter CYCLIC  = 0
)(
    input  wire          clk,
    input  wire          rst,

    input  wire          start,
    input  wire [AW-1:0] base,
    input  wire [31:0]   len,
    output wire          busy,

    output reg           cmd_valid,
    input  wire          cmd_ready,
    output reg  [AW-1:0] cmd_addr,
    input  wire          rdata_valid,
    input  wire [DW-1:0] rdata_data,

    output wire          out_valid,
    input  wire          out_ready,
    output wire [DW-1:0] out_data
);
    localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_DRAIN = 2'd2;
    localparam CAP = (1 << FIFO_AW);

    reg [1:0]        st;
    reg [AW-1:0]     base_r, base_n;
    reg [31:0]       len_r, len_n;
    reg [31:0]       idx;
    reg [FIFO_AW+2:0] outst;
    reg              fifo_clr;

    wire [FIFO_AW+1:0] level;
    wire cmd_fire = cmd_valid && cmd_ready;
    wire [FIFO_AW+3:0] used = {2'b0, level} + {1'b0, outst} + {{(FIFO_AW+3){1'b0}}, cmd_valid};
    wire room = used < (CAP - 1);
    wire more = (CYCLIC != 0) ? (len_r != 0) : (idx < len_r);

    assign busy = (st != S_IDLE) && ((st == S_DRAIN) || more || (outst != 0) || cmd_valid);

    sync_fifo #(.W(DW), .AW(FIFO_AW)) u_fifo (
        .clk(clk), .rst(rst), .clr(fifo_clr),
        .in_valid(rdata_valid && (st != S_DRAIN)), .in_ready(), .in_data(rdata_data),
        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data),
        .level(level)
    );

    always @(posedge clk) begin
        if (rst) begin
            st        <= S_IDLE;
            cmd_valid <= 1'b0;
            cmd_addr  <= {AW{1'b0}};
            outst     <= 0;
            idx       <= 32'd0;
            len_r     <= 32'd0;
            base_r    <= {AW{1'b0}};
            fifo_clr  <= 1'b0;
        end else begin
            fifo_clr <= 1'b0;
            outst <= outst + {{(FIFO_AW+2){1'b0}}, cmd_fire} - {{(FIFO_AW+2){1'b0}}, rdata_valid};

            if (cmd_fire) cmd_valid <= 1'b0;

            case (st)
            S_IDLE: begin
                if (start) begin
                    base_r <= base; len_r <= len; idx <= 32'd0;
                    st <= S_RUN;
                end
            end
            S_RUN: begin
                if (start) begin
                    base_n <= base; len_n <= len;
                    st <= S_DRAIN;
                end else if ((!cmd_valid || cmd_fire) && room && more) begin
                    cmd_valid <= 1'b1;
                    cmd_addr  <= base_r + idx[AW-1:0];
                    if ((CYCLIC != 0) && (idx == len_r - 1)) idx <= 32'd0;
                    else idx <= idx + 32'd1;
                end
            end
            S_DRAIN: begin
                // wait for the in-flight command and all read data, then flush
                if (!cmd_valid && (outst == 0) && !rdata_valid) begin
                    fifo_clr <= 1'b1;
                    base_r <= base_n; len_r <= len_n; idx <= 32'd0;
                    st <= S_RUN;
                end
            end
            default: st <= S_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
