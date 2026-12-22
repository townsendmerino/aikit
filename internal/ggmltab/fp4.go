package ggmltab

import "math"

// E2M1Doubled is ggml's kvalues_fp4 (kvalues_mxfp4): the 16 e2m1 values doubled, so the lookup stays integer.
// It pairs with the halved block scales below: half-scale · doubled value is the true product. MXFP4 and NVFP4
// both read it.
var E2M1Doubled = [16]int8{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}

// KValuesIQ4NL is ggml's kvalues_iq4nl: the 16-entry non-linear codebook shared by IQ4_NL and IQ4_XS.
var KValuesIQ4NL = [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

// IQ1Delta is ggml's IQ1S_DELTA (and IQ1M_DELTA): the offset added to every IQ1 grid value, its sign chosen per
// group.
const IQ1Delta = 0.125

// E8M0HalfTab is the 256-entry lookup table of E8M0ToF32Half, bit-identical for every uint8 input.
var E8M0HalfTab [256]float32

// UE4M3HalfTab is the 256-entry lookup table of UE4M3ToF32Half, bit-identical for every uint8 input.
var UE4M3HalfTab [256]float32

func init() {
	for x := range 256 {
		E8M0HalfTab[x] = e8m0ToF32Half(uint8(x))
		UE4M3HalfTab[x] = ue4m3ToF32Half(uint8(x))
	}
}

// E8M0ToF32Half converts an 8-bit e8m0 block scale to float32 as ggml's ggml_e8m0_to_fp32_half does: x < 2 is a
// subnormal bit pattern, else the exponent field is x-1. The bit formula is exact by construction and needs no libm
// call; float32(math.Pow(2, x-128)) is bit-identical for every input, since 2^-128 and 2^-127 are float32 subnormals.
func E8M0ToF32Half(x uint8) float32 { return E8M0HalfTab[x] }

func e8m0ToF32Half(x uint8) float32 {
	var bits uint32
	if x < 2 {
		bits = uint32(0x00200000) << uint32(x)
	} else {
		bits = uint32(x-1) << 23
	}
	return math.Float32frombits(bits)
}

// UE4M3ToF32Half decodes an NVFP4 sub-block scale as ggml's ggml_ue4m3_to_fp32 does: bits 6..3 are the exponent
// (bias 7), bits 2..0 the mantissa, bit 7 is ignored, and 0x00 and 0x7F decode to zero. The result is halved, pairing
// with E2M1Doubled. Every nonzero result is a power of two times a 4-bit mantissa, so it and its product with a table
// entry are exact.
func UE4M3ToF32Half(x uint8) float32 { return UE4M3HalfTab[x] }

func ue4m3ToF32Half(x uint8) float32 {
	if x == 0 || x == 0x7F {
		return 0
	}
	exp := int(x>>3) & 0xF
	man := float32(x & 0x7)
	if exp == 0 {
		return float32(math.Ldexp(float64(man), -9)) * 0.5
	}
	return float32(math.Ldexp(float64(1+man/8), exp-7)) * 0.5
}
