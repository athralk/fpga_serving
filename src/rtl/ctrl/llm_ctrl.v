// llm_ctrl.v
// Hardwired decode sequencer: one token id in -> one token id out.
//
//   token:  pop global header -> token_init (embedding + rope row)
//   layer:  0 NQ(X,norm) -> RSQRT -> 1 GEMV QKV (bias,rope -> QKV)
//           2 KV pack/append   3 ATTENTION (-> O)
//           4 NQ(O)            5 GEMV O    (x += .)
//           6 NQ(X,norm)-> RSQRT -> 7 GEMV GATE/UP (silu*mul -> H)
//           8 NQ(H)            9 GEMV DOWN (x += .)
//   final: 10 NQ(X,norm) -> RSQRT -> 11 GEMV LM-head (argmax) -> token out
//
// The vecmem absmax tracker is cleared at the start of every producer op, so
// each NQ sees the absmax of the vector it is about to quantize.
`default_nettype none

module llm_ctrl #(
    parameter F        = 16,
    parameter N_LAYERS = 24,
    parameter CTX_LOG2 = 11
)(
    input  wire        clk,
    input  wire        rst,

    // host side
    input  wire        run,            // weights are loaded, weight stream running
    input  wire        seq_reset,      // pos <- 0 (new conversation)
    input  wire        tok_valid,
    output wire        tok_ready,
    input  wire [17:0] tok_in,
    output reg         tok_out_valid,
    output reg  [17:0] tok_out,
    output reg  [CTX_LOG2-1:0] pos,
    output wire        busy,
    output reg         err_hdr,

    // global header from the weight stream
    input  wire        w_valid,
    output wire        w_ready,
    input  wire [511:0] w_data,

    // phase select for the shared ports
    output reg  [2:0]  phase,
    output reg  [4:0]  layer,
    output reg  [17:0] tok,
    output reg  signed [7:0] emb_shift,
    output reg         vm_amax_clr,

    // token_init
    output reg         ti_start,
    input  wire        ti_done,
    // norm_quant
    output reg         nq_start,
    output reg  [9:0]  nq_base,
    output reg  [9:0]  nq_lines,
    input  wire        nq_done,
    input  wire signed [7:0] nq_shift,
    input  wire [47:0] nq_sumsq,
    // rsqrt
    output reg         rs_start,
    output wire [47:0] rs_S,
    input  wire        rs_done,
    input  wire [17:0] rs_rm,
    input  wire [7:0]  rs_re,
    // gemv + epilogue
    output reg         gv_start,
    output reg  [2:0]  gv_mode,
    output reg  [17:0] gv_M,
    output reg  signed [7:0] gv_sh_dyn,
    output reg  [9:0]  gv_out_line,
    input  wire        ep_done,
    input  wire        am_valid,
    input  wire [19:0] am_idx,
    input  wire signed [7:0] hdr_sk,
    input  wire signed [7:0] hdr_sv,
    output reg  signed [7:0] sk,
    output reg  signed [7:0] sv,
    // kv_pack
    output reg         kv_start,
    input  wire        kv_done,
    // attention
    output reg         at_start,
    input  wire        at_done
);
    localparam PH_IDLE = 3'd0, PH_INIT = 3'd1, PH_NQ = 3'd2, PH_GEMV = 3'd3,
               PH_KV = 3'd4, PH_ATT = 3'd5;
    localparam M_STORE = 3'd0, M_QKV = 3'd1, M_RESID = 3'd2, M_SWIGLU = 3'd3, M_ARGMAX = 3'd4;
    localparam L_X = 10'd0, L_QKV = 10'd128, L_O = 10'd288, L_H = 10'd416;
    localparam signed [7:0] FS = F;

    localparam C_IDLE = 4'd0, C_GHDR = 4'd1, C_INIT = 4'd2, C_DISPATCH = 4'd3,
               C_NQ = 4'd4, C_RSQ = 4'd5, C_GEMV = 4'd6, C_KV = 4'd7, C_ATT = 4'd8,
               C_SETTLE = 4'd9, C_NEXT = 4'd10, C_OUT = 4'd11;

    reg [3:0] st;
    reg [3:0] step;
    reg [2:0] settle;
    reg       nq_norm;

    assign tok_ready = (st == C_IDLE) && run;
    assign w_ready   = (st == C_GHDR);
    assign busy      = (st != C_IDLE);
    assign rs_S      = nq_sumsq;

    always @(posedge clk) begin
        if (rst) begin
            st <= C_IDLE; pos <= 0; phase <= PH_IDLE; err_hdr <= 1'b0;
            tok_out_valid <= 1'b0;
            ti_start <= 0; nq_start <= 0; rs_start <= 0; gv_start <= 0;
            kv_start <= 0; at_start <= 0; vm_amax_clr <= 0;
        end else begin
            tok_out_valid <= 1'b0;
            ti_start <= 0; nq_start <= 0; rs_start <= 0; gv_start <= 0;
            kv_start <= 0; at_start <= 0; vm_amax_clr <= 0;

            case (st)
            C_IDLE: begin
                phase <= PH_IDLE;
                if (seq_reset) pos <= 0;
                else if (tok_valid && run) begin
                    tok <= tok_in;
                    st <= C_GHDR;
                end
            end
            C_GHDR: if (w_valid) begin
                if (w_data[7:0] != 8'h5A) err_hdr <= 1'b1;
                emb_shift <= w_data[15:8];
                phase <= PH_INIT; vm_amax_clr <= 1'b1; ti_start <= 1'b1;
                st <= C_INIT;
            end
            C_INIT: if (ti_done) begin
                layer <= 5'd0; step <= 4'd0;
                settle <= 3'd0; st <= C_SETTLE;
            end

            // ------------------------------------------------ op dispatch
            C_DISPATCH: begin
                case (step)
                4'd0, 4'd6, 4'd10: begin           // NQ(X) with norm
                    phase <= PH_NQ; nq_start <= 1'b1; nq_base <= L_X; nq_lines <= 10'd112;
                    nq_norm <= 1'b1; st <= C_NQ;
                end
                4'd4: begin                          // NQ(O)
                    phase <= PH_NQ; nq_start <= 1'b1; nq_base <= L_O; nq_lines <= 10'd112;
                    nq_norm <= 1'b0; st <= C_NQ;
                end
                4'd8: begin                          // NQ(H)
                    phase <= PH_NQ; nq_start <= 1'b1; nq_base <= L_H; nq_lines <= 10'd608;
                    nq_norm <= 1'b0; st <= C_NQ;
                end
                4'd1, 4'd5, 4'd7, 4'd9, 4'd11: begin // GEMV
                    phase <= PH_GEMV; gv_start <= 1'b1; vm_amax_clr <= 1'b1;
                    case (step)
                    4'd1:  begin gv_mode <= M_QKV;    gv_out_line <= L_QKV; end
                    4'd5:  begin gv_mode <= M_RESID;  gv_out_line <= L_X;   end
                    4'd7:  begin gv_mode <= M_SWIGLU; gv_out_line <= L_H;   end
                    4'd9:  begin gv_mode <= M_RESID;  gv_out_line <= L_X;   end
                    default: begin gv_mode <= M_ARGMAX; gv_out_line <= L_X; end
                    endcase
                    st <= C_GEMV;
                end
                4'd2: begin
                    sk <= hdr_sk; sv <= hdr_sv;      // QKV header shifts
                    phase <= PH_KV; kv_start <= 1'b1; st <= C_KV;
                end
                default: begin                       // 3: attention
                    phase <= PH_ATT; at_start <= 1'b1; vm_amax_clr <= 1'b1; st <= C_ATT;
                end
                endcase
            end

            C_NQ: if (nq_done) begin
                if (nq_norm) begin
                    rs_start <= 1'b1; st <= C_RSQ;
                end else begin
                    gv_M <= 18'd1; gv_sh_dyn <= -nq_shift;
                    st <= C_NEXT;
                end
            end
            C_RSQ: if (rs_done) begin
                gv_M <= rs_rm; gv_sh_dyn <= $signed(rs_re) - FS;
                st <= C_NEXT;
            end
            C_GEMV: begin
                if (gv_mode == M_ARGMAX) begin
                    if (am_valid) begin tok_out <= am_idx[17:0]; st <= C_OUT; end
                end else if (ep_done) st <= C_NEXT;
            end
            C_KV:  if (kv_done) st <= C_NEXT;
            C_ATT: if (at_done) st <= C_NEXT;

            C_NEXT: begin
                settle <= 3'd0;
                if (step == 4'd9) begin
                    if (layer == N_LAYERS - 1) step <= 4'd10;
                    else begin layer <= layer + 5'd1; step <= 4'd0; end
                end else step <= step + 4'd1;
                st <= C_SETTLE;
            end
            C_SETTLE: begin                          // let vecmem/amax pipelines settle
                settle <= settle + 3'd1;
                if (settle == 3'd3) st <= C_DISPATCH;
            end

            C_OUT: begin
                tok_out_valid <= 1'b1;
                if (pos != {CTX_LOG2{1'b1}}) pos <= pos + 1'b1;
                phase <= PH_IDLE;
                st <= C_IDLE;
            end
            default: st <= C_IDLE;
            endcase
        end
    end
endmodule

`default_nettype wire
