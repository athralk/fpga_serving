// llm_funcs.vh -- small shared functions, `include inside a module body.

// Number of bits needed to represent unsigned v (0 for v == 0).
function [5:0] bitlen32;
    input [31:0] v;
    integer i;
    begin
        bitlen32 = 6'd0;
        for (i = 0; i < 32; i = i + 1)
            if (v[i]) bitlen32 = i + 1;
    end
endfunction

// Block-float exponent for int16 packing: shift s such that (amax >> s) < 2**15.
// s = bitlen(amax) - 15, range [-15, 17].
function signed [7:0] bfp_shift16;
    input [31:0] amax;
    begin
        bfp_shift16 = $signed({2'b00, bitlen32(amax)}) - 8'sd15;
    end
endfunction

// |x| for signed 32-bit as unsigned 32-bit (|-2^31| = 2^31, no overflow).
function [31:0] abs32;
    input [31:0] x;
    begin
        abs32 = x[31] ? (~x + 32'd1) : x;
    end
endfunction
