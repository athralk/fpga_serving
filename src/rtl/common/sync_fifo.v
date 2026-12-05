// sync_fifo.v
// First-word-fall-through synchronous FIFO with valid/ready on both sides.
// Storage is a simple-dual-port RAM (BRAM/LUTRAM inferred) behind a 2-entry
// output queue, so out_data is combinationally valid while out_valid is high.
//
// level = words stored (RAM + output queue + in-flight RAM read). Upstream
// credit logic uses it to never overflow.
`default_nettype none

module sync_fifo #(
    parameter W  = 512,
    parameter AW = 6               // RAM depth = 2**AW (total capacity 2**AW + 2)
)(
    input  wire          clk,
    input  wire          rst,
    input  wire          clr,      // synchronous flush

    input  wire          in_valid,
    output wire          in_ready,
    input  wire [W-1:0]  in_data,

    output wire          out_valid,
    input  wire          out_ready,
    output wire [W-1:0]  out_data,

    output wire [AW+1:0] level
);
    localparam DEPTH = 1 << AW;

    reg [W-1:0] mem [0:DEPTH-1];
    reg [AW:0]  wptr, rptr;

    wire [AW:0] mcount   = wptr - rptr;
    wire        mem_empty = (mcount == 0);
    wire        mem_full  = mcount[AW];
    wire        push_mem  = in_valid && !mem_full;
    assign in_ready = !mem_full;

    // output queue
    reg [W-1:0] q0, q1;
    reg [1:0]   occ;
    reg         pend;              // RAM read issued last cycle, data in mem_q
    reg [W-1:0] mem_q;

    wire pop = (occ != 2'd0) && out_ready;
    wire [2:0] reserved = {1'b0, occ} + {2'b0, pend} - {2'b0, pop};
    wire rd_issue = !mem_empty && (reserved < 3'd2);

    assign out_valid = (occ != 2'd0);
    assign out_data  = q0;
    assign level     = {1'b0, mcount} + {{AW{1'b0}}, occ} + {{(AW+1){1'b0}}, pend};

    always @(posedge clk) begin
        if (push_mem) mem[wptr[AW-1:0]] <= in_data;
    end

    always @(posedge clk) begin
        if (rd_issue) mem_q <= mem[rptr[AW-1:0]];
    end

    always @(posedge clk) begin
        if (rst || clr) begin
            wptr <= 0;
            rptr <= 0;
            pend <= 1'b0;
            occ  <= 2'd0;
        end else begin
            if (push_mem) wptr <= wptr + 1'b1;
            if (rd_issue) rptr <= rptr + 1'b1;
            pend <= rd_issue;
            case ({pend, pop})
                2'b01: begin q0 <= q1; occ <= occ - 2'd1; end
                2'b10: begin
                    if (occ == 2'd0) q0 <= mem_q; else q1 <= mem_q;
                    occ <= occ + 2'd1;
                end
                2'b11: begin
                    if (occ == 2'd1) q0 <= mem_q;
                    else begin q0 <= q1; q1 <= mem_q; end
                end
                default: ;
            endcase
        end
    end
endmodule

`default_nettype wire
