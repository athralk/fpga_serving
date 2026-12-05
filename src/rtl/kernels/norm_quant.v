// norm_quant.v
// One pass over an int32 (Q.F) vector in vecmem -> int16 block-float lines in
// aline_buf, plus sum of squares of the int16 values (for RMSNorm).
//
//   s       = bitlen(amax) - 15                (amax from the vecmem tracker)
//   a[i]    = sat16(round(x[i] / 2**s))        (rshift_round_sat)
//   sumsq   = sum a[i]**2
//
// RMSNorm then costs nothing more: gamma*sqrt(D) is folded into the next
// weight matrix offline and 1/sqrt(sumsq) becomes the GEMV output scale
// (see rsqrt_unit / docs/spec.md). 8 elements per cycle.
`default_nettype none

module norm_quant (
    input  wire          clk,
    input  wire          rst,

    input  wire          start,
    input  wire [9:0]    base_line,
    input  wire [9:0]    n_lines,        // multiple of 16
    input  wire [31:0]   amax,
    output reg           done,
    output reg  signed [7:0] shift,
    output reg  [47:0]   sumsq,

    output reg           vm_rd_en,
    output reg  [9:0]    vm_rd_line,
    input  wire [255:0]  vm_rd_data,

    output reg           al_wr_en,
    output reg  [5:0]    al_wr_line,
    output reg  [2047:0] al_wr_data
);
    `include "llm_funcs.vh"

    reg        run;
    reg [9:0]  rd_cnt;          // lines issued
    reg [9:0]  wr_cnt;          // lines packed
    reg        v1, v2;          // pipeline valids
    reg [127:0] q2;             // 8 x int16
    reg [33:0]  sq2;
    reg [3:0]   pcnt;
    reg [2047:0] pack;

    // stage 1 -> combinational quantize of the 8 lanes read last cycle
    wire [127:0] qc;
    wire [31:0]  sqc [0:7];
    genvar l;
    generate
        for (l = 0; l < 8; l = l + 1) begin : g_lane
            wire signed [15:0] qv;
            rshift_round_sat #(.IN_W(32), .OUT_W(16)) u_q (
                .x(vm_rd_data[32*l +: 32]), .sh(shift), .y(qv));
            assign qc[16*l +: 16] = qv;
            assign sqc[l] = qv * qv;
        end
    endgenerate
    wire [33:0] sqsum = sqc[0] + sqc[1] + sqc[2] + sqc[3] + sqc[4] + sqc[5] + sqc[6] + sqc[7];

    always @(posedge clk) begin
        if (rst) begin
            run <= 1'b0; done <= 1'b0; vm_rd_en <= 1'b0;
            v1 <= 1'b0; v2 <= 1'b0; al_wr_en <= 1'b0;
        end else begin
            done     <= 1'b0;
            al_wr_en <= 1'b0;

            if (start) begin
                shift  <= bfp_shift16(amax);
                sumsq  <= 48'd0;
                rd_cnt <= 10'd0;
                wr_cnt <= 10'd0;
                pcnt   <= 4'd0;
                al_wr_line <= 6'd0;
                run    <= 1'b1;
            end

            // stage 0: issue line reads
            vm_rd_en <= 1'b0;
            if (run && !start && (rd_cnt != n_lines)) begin
                vm_rd_en   <= 1'b1;
                vm_rd_line <= base_line + rd_cnt;
                rd_cnt     <= rd_cnt + 10'd1;
            end
            v1 <= vm_rd_en;

            // stage 1 -> 2: quantize + squares
            v2 <= v1;
            if (v1) begin
                q2  <= qc;
                sq2 <= sqsum;
            end

            // stage 2: accumulate + pack 16 lines -> one 2048-bit aline
            if (v2) begin
                sumsq <= sumsq + {14'd0, sq2};
                pack  <= {q2, pack[2047:128]};
                pcnt  <= pcnt + 4'd1;
                wr_cnt <= wr_cnt + 10'd1;
                if (pcnt == 4'd15) begin
                    al_wr_en   <= 1'b1;
                    al_wr_data <= {q2, pack[2047:128]};
                end
                if (wr_cnt == n_lines - 10'd1) begin
                    run  <= 1'b0;
                    done <= 1'b1;
                end
            end
            if (al_wr_en) al_wr_line <= al_wr_line + 6'd1;
        end
    end
endmodule

`default_nettype wire
