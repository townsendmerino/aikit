package embed

import (
	"encoding/binary"
	"math"

	"github.com/townsendmerino/aikit/internal/half"
)

// GGML block dequantizers — one function per quantization type, moved out of
// gguf.go (which keeps the format-parsing and accessor surface) to keep each
// file's scope narrow, mirroring the ann/ convention of splitting one type's
// concerns across sibling files (flat_i8.go vs flat_i8_mmap.go vs
// flat_i8_persist.go) rather than one file per type.

// kvaluesIQ4NL is the 16-entry non-linear codebook shared by IQ4_NL and IQ4_XS:
// a 4-bit code indexes one of these int8 levels (ggml's kvalues_iq4nl), scaled by
// the block's f16 (and, for IQ4_XS, per-sub-block) scale. Unlike the linear
// Q4_* quants there is no `code-8` recentering — the codebook is the mapping.
var kvaluesIQ4NL = [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

// dequantRange dequantizes the block-aligned element range [start, start+len(dst))
// of a tensor's raw bytes into dst, dispatching to the per-block kernels. blockElems is the
// type's block size (from ggmlBlockElems). The caller validates alignment.
func dequantRange(typ uint32, raw []byte, start int, dst []float32, blockElems int) {
	switch typ {
	case ggmlTypeF32:
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*(start+i):]))
		}
	case ggmlTypeF16:
		for i := range dst {
			dst[i] = half.ToF32(binary.LittleEndian.Uint16(raw[2*(start+i):]))
		}
	case ggmlTypeBF16:
		for i := range dst {
			dst[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw[2*(start+i):])) << 16)
		}
	default:
		first := start / blockElems
		for k := 0; k*blockElems < len(dst); k++ {
			out := dst[k*blockElems : (k+1)*blockElems]
			switch typ {
			case ggmlTypeQ8_0:
				dequantQ8_0Block(raw, first+k, out)
			case ggmlTypeQ4_0:
				dequantQ4_0Block(raw, first+k, out)
			case ggmlTypeQ4_1:
				dequantQ4_1Block(raw, first+k, out)
			case ggmlTypeQ5_0:
				dequantQ5_0Block(raw, first+k, out)
			case ggmlTypeQ5_1:
				dequantQ5_1Block(raw, first+k, out)
			case ggmlTypeQ2_K:
				dequantQ2KBlock(raw, first+k, out)
			case ggmlTypeQ3_K:
				dequantQ3KBlock(raw, first+k, out)
			case ggmlTypeQ4_K:
				dequantQ4KBlock(raw, first+k, out)
			case ggmlTypeQ5_K:
				dequantQ5KBlock(raw, first+k, out)
			case ggmlTypeQ6_K:
				dequantQ6KBlock(raw, first+k, out)
			case ggmlTypeIQ4NL:
				dequantIQ4NLBlock(raw, first+k, out)
			case ggmlTypeMXFP4:
				dequantMXFP4Block(raw, first+k, out)
			case ggmlTypeNVFP4:
				dequantNVFP4Block(raw, first+k, out)
			case ggmlTypeQ2_0:
				dequantQ2_0Block(raw, first+k, out)
			case ggmlTypeIQ4XS:
				dequantIQ4XSBlock(raw, first+k, out)
			case ggmlTypeIQ1S:
				dequantIQ1SBlock(raw, first+k, out)
			case ggmlTypeIQ1M:
				dequantIQ1MBlock(raw, first+k, out)
			case ggmlTypeTQ1_0:
				dequantTQ1_0Block(raw, first+k, out)
			case ggmlTypeTQ2_0:
				dequantTQ2_0Block(raw, first+k, out)
			case ggmlTypeIQ2XXS:
				dequantIQ2XXSBlock(raw, first+k, out)
			case ggmlTypeIQ2XS:
				dequantIQ2XSBlock(raw, first+k, out)
			case ggmlTypeIQ3XXS:
				dequantIQ3XXSBlock(raw, first+k, out)
			case ggmlTypeIQ2S:
				dequantIQ2SBlock(raw, first+k, out)
			case ggmlTypeIQ3S:
				dequantIQ3SBlock(raw, first+k, out)
			}
		}
	}
}

// dequantQ8_0Block dequantizes one 32-element Q8_0 block (b) into out[:32]: a
// f16 scale d then 32 int8 q; value = d*q.
func dequantQ8_0Block(raw []byte, blk int, out []float32) {
	base := blk * 34
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+34]
	out = out[:32:32]
	qs = qs[:32:32]
	for i := range 32 {
		out[i] = float32(int8(qs[i])) * d
	}
}

// dequantQ4_0Block dequantizes one 32-element Q4_0 block (b) into out[:32]: a f16
// scale d then 16 packed bytes; low nibble of byte i is element i, high nibble is
// element i+16, each recentered by -8: value = d*(nibble-8).
func dequantQ4_0Block(raw []byte, blk int, out []float32) {
	base := blk * 18
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+18]
	out = out[:32:32]
	qs = qs[:16:16]
	for i := range 16 {
		v := qs[i]
		out[i] = float32(int(v&0x0F)-8) * d
		out[i+16] = float32(int(v>>4)-8) * d
	}
}

// dequantQ5_0Block dequantizes one 32-element Q5_0 block (b) into out[:32]: a f16
// scale d, a 4-byte qh carrying each element's 5th (high) bit, then 16 packed low
// nibbles. For element j the code is (low nibble | high bit << 4) ∈ [0,31],
// recentered by -16: value = d*(code-16). Mirrors ggml's dequantize_row_q5_0.
func dequantQ5_0Block(raw []byte, blk int, out []float32) {
	base := blk * 22
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qh := binary.LittleEndian.Uint32(raw[base+2:])
	qs := raw[base+6 : base+22]
	out = out[:32:32]
	qs = qs[:16:16]
	for j := range 16 {
		xh0 := byte(((qh >> uint(j)) << 4) & 0x10) // bit j → bit 4
		xh1 := byte((qh >> uint(j+12)) & 0x10)     // bit j+16 → bit 4
		q0 := int32((qs[j]&0x0F)|xh0) - 16
		q1 := int32((qs[j]>>4)|xh1) - 16
		out[j] = float32(q0) * d
		out[j+16] = float32(q1) * d
	}
}

// q6kBlockScales is the prologue the Q6_K kernels share with the scalar's arithmetic: the sixteen multipliers d·scale
// of the super-block at raw[base:], each one float32 product, as dequantQ6KBlockScalar computes it. They are in the
// order the kernels read them: ds[4*(2*chunk+is)+k] scales the 16 weights at out[128*chunk+32*k+16*is:].
func q6kBlockScales(raw []byte, base int) (ds [16]float32) {
	sc := raw[base+192 : base+208]
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base+208:]))
	for chunk := range 2 {
		for is := range 2 {
			for k := range 4 {
				ds[4*(2*chunk+is)+k] = d * float32(int8(sc[8*chunk+is+2*k]))
			}
		}
	}
	return ds
}

// dequantQ6KBlockScalar dequantizes one 256-element Q6_K super-block (sb) into out[:256]: the portable body, and the
// oracle the vector kernels behind dequantQ6KBlock are held to bit for bit (TestDequantQ6KBlock_matchesScalar).
// Layout (210 bytes): ql[128] (low 4 bits), qh[64] (high 2 bits), scales[16]
// (int8), d (f16 super-scale). Mirrors ggml's dequantize_row_q6_K: a 6-bit quant
// q∈[0,63] recentered by -32, scaled by its sub-block int8 scale and d.
func dequantQ6KBlockScalar(raw []byte, sb int, out []float32) {
	base := sb * 210
	ql := raw[base : base+128]
	qh := raw[base+128 : base+192]
	sc := raw[base+192 : base+208] // int8 scales
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base+208:]))
	out = out[:256:256]
	for chunk := range 2 {
		n0 := chunk * 128
		qlo := ql[chunk*64 : chunk*64+64]
		qho := qh[chunk*32 : chunk*32+32]
		sco := sc[chunk*8 : chunk*8+8]
		// Hoist d·scale out of the element loop (audit M-24). `is` takes only two
		// values across the 32 iterations, so this recomputed the same eight
		// products 16 times each — four f32 multiplies per output element, on a
		// load-time path that runs over every tensor in the file.
		//
		// BIT-IDENTICAL, and the grouping is what makes it so: the original is
		// `d * float32(scale) * float32(q)`, which Go evaluates left to right as
		// `(d*scale) * q`. Precomputing `d*scale` keeps the same two roundings in
		// the same order. It would NOT be safe had the source been written
		// `d * (scale * q)`. TestDequantQ6KBlock_hoistIsBitIdentical compares
		// BITS against the pre-hoist body and was checked to fail on a 1-ULP
		// perturbation.
		var ds [2][4]float32
		for is := range 2 {
			ds[is][0] = d * float32(int8(sco[is+0]))
			ds[is][1] = d * float32(int8(sco[is+2]))
			ds[is][2] = d * float32(int8(sco[is+4]))
			ds[is][3] = d * float32(int8(sco[is+6]))
		}
		for l := range 32 {
			s := &ds[l/16]
			q1 := int8((qlo[l]&0x0F)|(((qho[l]>>0)&3)<<4)) - 32
			q2 := int8((qlo[l+32]&0x0F)|(((qho[l]>>2)&3)<<4)) - 32
			q3 := int8((qlo[l]>>4)|(((qho[l]>>4)&3)<<4)) - 32
			q4 := int8((qlo[l+32]>>4)|(((qho[l]>>6)&3)<<4)) - 32
			out[n0+l+0] = s[0] * float32(q1)
			out[n0+l+32] = s[1] * float32(q2)
			out[n0+l+64] = s[2] * float32(q3)
			out[n0+l+96] = s[3] * float32(q4)
		}
	}
}

// dequantQ4_1Block dequantizes one 32-element Q4_1 block (b) into out[:32]: a f16 scale d, a f16 min m,
// then 16 bytes whose low nibble is element j and high nibble element j+16; value = q·d + m.
func dequantQ4_1Block(raw []byte, blk int, out []float32) {
	base := blk * 20
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	m := half.ToF32(binary.LittleEndian.Uint16(raw[base+2:]))
	qs := raw[base+4 : base+20]
	out = out[:32:32]
	for j := range 16 {
		out[j] = float32(qs[j]&0x0F)*d + m
		out[j+16] = float32(qs[j]>>4)*d + m
	}
}

// dequantQ5_1Block dequantizes one 32-element Q5_1 block (b) into out[:32]: a f16 scale d, a f16 min m,
// a little-endian u32 qh whose bit i is element i's fifth bit, then 16 bytes of low nibbles as in Q4_1;
// value = q·d + m.
func dequantQ5_1Block(raw []byte, blk int, out []float32) {
	base := blk * 24
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	m := half.ToF32(binary.LittleEndian.Uint16(raw[base+2:]))
	qh := binary.LittleEndian.Uint32(raw[base+4:])
	qs := raw[base+8 : base+24]
	out = out[:32:32]
	for j := range 16 {
		x0 := qs[j]&0x0F | byte(qh>>j&1)<<4
		x1 := qs[j]>>4 | byte(qh>>(j+16)&1)<<4
		out[j] = float32(x0)*d + m
		out[j+16] = float32(x1)*d + m
	}
}

// dequantIQ4NLBlock dequantizes one 32-element IQ4_NL block (b) into out[:32].
// Layout (18 bytes, same size as Q4_0): a f16 scale d then 16 packed bytes; the
// low nibble of byte j indexes element j and the high nibble element j+16 — each
// nibble looked up in the kvaluesIQ4NL codebook: value = d·kvaluesIQ4NL[code].
func dequantIQ4NLBlock(raw []byte, blk int, out []float32) {
	base := blk * 18
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+18]
	out = out[:32:32]
	qs = qs[:16:16]
	for j := range 16 {
		out[j] = d * float32(kvaluesIQ4NL[qs[j]&0x0F])
		out[j+16] = d * float32(kvaluesIQ4NL[qs[j]>>4])
	}
}

// mxfp4KValues is the e2m1 dequant table (the 16 representable FP4 values, doubled
// so the lookup stays integer — paired with the HALF-scale e8m0 below, d·half ·
// value·2 recovers the true product). ref: gguf/quants.py MXFP4.kvalues; OCP MX v1.0.
var mxfp4KValues = [16]int8{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}

// e8m0ToF32Half converts an 8-bit e8m0 block scale to float32, matching ggml's
// ggml_e8m0_to_fp32_half (gguf/quants.py MXFP4.e8m0_to_fp32_half): x<2 is a
// subnormal bit pattern, else the exponent field is x-1.
//
// The bit formula is used because it is exact by construction and needs no libm
// call — NOT because 2^(x-128) would be wrong. This comment used to say the
// subnormals at x∈{0,1} depend on it; measured 2026-09-06 over all 256 inputs,
// float32(math.Pow(2, x-128)) is bit-identical everywhere, because 2^-128 and
// 2^-127 are exactly representable as float32 subnormals (which reach 2^-149).
// The old wording would have told anyone simplifying this that they had broken
// something they had not, which is worse than saying nothing.
func e8m0ToF32Half(x uint8) float32 {
	var bits uint32
	if x < 2 {
		bits = uint32(0x00200000) << uint32(x)
	} else {
		bits = uint32(x-1) << 23
	}
	return math.Float32frombits(bits)
}

// dequantMXFP4Block dequantizes one 17-byte MXFP4 (OCP FP4, ggml type 39) block into
// out[:32]: byte 0 is the e8m0 power-of-two block scale, bytes 1..16 each pack two
// e2m1 4-bit values (element j in the low nibble, j+16 in the high nibble — matching
// gguf/quants.py's reshape((n,2,16)) split). Used by gpt-oss's MXFP4 expert weights.
func dequantMXFP4Block(raw []byte, blk int, out []float32) {
	base := blk * 17
	d := e8m0ToF32Half(raw[base])
	qs := raw[base+1 : base+17]
	out = out[:32:32]
	qs = qs[:16:16]
	for j := range 16 {
		out[j] = d * float32(mxfp4KValues[qs[j]&0x0F])
		out[j+16] = d * float32(mxfp4KValues[qs[j]>>4])
	}
}

// qkNVFP4 is the NVFP4 block size (ggml's QK_NVFP4): four 16-element sub-blocks.
const qkNVFP4 = 64

// qkQ2_0 is the Q2_0 block size (ggml's QK2_0).
const qkQ2_0 = 64

// dequantQ2_0Block dequantizes one 18-byte Q2_0 (ggml type 42) block into out[:64]: an f16 scale d, then
// 16 bytes holding four 2-bit codes each, low bits first, so element j is code (qs[j/4] >> 2*(j%4)) & 3.
// Codes 0..3 mean -1, 0, +1, +2, and the value is (code-1)*d (ggml's dequantize_row_q2_0).
func dequantQ2_0Block(raw []byte, blk int, out []float32) {
	base := blk * 18
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+18 : base+18]
	out = out[:qkQ2_0:qkQ2_0]
	for i, q := range qs {
		o := out[4*i : 4*i+4 : 4*i+4]
		o[0] = float32(int(q&3)-1) * d
		o[1] = float32(int(q>>2&3)-1) * d
		o[2] = float32(int(q>>4&3)-1) * d
		o[3] = float32(int(q>>6)-1) * d
	}
}

// ue4m3ToF32Half decodes an NVFP4 sub-block scale as ggml's ggml_ue4m3_to_fp32 does: bits 6..3 are the
// exponent (bias 7), bits 2..0 the mantissa, bit 7 is ignored, and 0x00 and 0x7F decode to zero. The result
// is halved, pairing with the doubled e2m1 table mxfp4KValues as e8m0ToF32Half does for MXFP4. Every
// nonzero result is a power of two times a 4-bit mantissa, so it and its product with a table entry are exact.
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

// dequantNVFP4Block dequantizes one 36-byte NVFP4 (ggml type 40) block into out[:64]. Bytes 0..3 are the
// ue4m3 scales of the four 16-element sub-blocks; bytes 4..35 hold 8 bytes per sub-block, and within
// sub-block s byte j's low nibble is element 16s+j and its high nibble element 16s+j+8 (ggml's
// dequantize_row_nvfp4). The per-tensor scale is a separate GGUF tensor the caller applies.
func dequantNVFP4Block(raw []byte, blk int, out []float32) {
	base := blk * 36
	out = out[:qkNVFP4:qkNVFP4]
	for s := range 4 {
		d := ue4m3ToF32Half(raw[base+s])
		qs := raw[base+4+8*s : base+4+8*s+8]
		o := out[16*s : 16*s+16]
		for j := range 8 {
			o[j] = d * float32(mxfp4KValues[qs[j]&0x0F])
			o[j+8] = d * float32(mxfp4KValues[qs[j]>>4])
		}
	}
}

// dequantIQ4XSBlock dequantizes one 256-element IQ4_XS super-block (sb) into
// out[:256]. Layout (136 bytes): d (f16 super-scale), scales_h (u16), scales_l[4],
// qs[128]. The super-block splits into eight 32-element sub-blocks; sub-block ib
// has a 6-bit scale ls assembled from scales_l (low 4 bits) and scales_h (high 2
// bits), recentered by −32: dl = d·(ls−32). Each nibble of qs indexes the shared
// kvaluesIQ4NL codebook (low → element j, high → j+16 within the sub-block).
func dequantIQ4XSBlock(raw []byte, sb int, out []float32) {
	base := sb * 136
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	scalesH := binary.LittleEndian.Uint16(raw[base+2:])
	scalesL := raw[base+4 : base+8]
	qs := raw[base+8 : base+136]
	out = out[:256:256]
	for ib := range 8 { // eight 32-element sub-blocks
		ls := int((scalesL[ib/2]>>(4*(ib%2)))&0x0F) | int((scalesH>>(2*ib))&3)<<4
		dl := d * float32(ls-32)
		q := qs[ib*16 : ib*16+16]
		base2 := ib * 32
		for j := range 16 {
			out[base2+j] = dl * float32(kvaluesIQ4NL[q[j]&0x0F])
			out[base2+j+16] = dl * float32(kvaluesIQ4NL[q[j]>>4])
		}
	}
}

// iq1Delta is ggml's IQ1S_DELTA (and IQ1M_DELTA): the offset added to every IQ1 grid value, its sign
// chosen per group.
const iq1Delta = 0.125

// dequantIQ1SBlock dequantizes one 256-element IQ1_S super-block (sb) into out[:256]. Layout (50 bytes):
// d (f16), qs[32] (low 8 bits of each iq1sGrid index, 8 elements each), then one little-endian u16 per
// 32-element sub-block: bits 0..11 the high 3 bits of its four indices, bits 12..14 a 3-bit scale
// (dl = d·(2s+1)), bit 15 the sign of the delta. value = dl·(grid ± iq1Delta). Mirrors ggml's
// dequantize_row_iq1_s.
func dequantIQ1SBlock(raw []byte, sb int, out []float32) {
	base := sb * 50
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+34]
	out = out[:256:256]
	for ib := range 8 {
		qh := binary.LittleEndian.Uint16(raw[base+34+2*ib:])
		dl := d * float32(2*((qh>>12)&7)+1)
		delta := float32(iq1Delta)
		if qh&0x8000 != 0 {
			delta = -iq1Delta
		}
		for l := range 4 {
			idx := int(qs[4*ib+l]) | int((qh>>(3*l))&7)<<8
			g := iq1sGrid[idx*8 : idx*8+8]
			o := out[32*ib+8*l : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = dl * (float32(g[j]) + delta)
			}
		}
	}
}

// dequantIQ1MBlock dequantizes one 256-element IQ1_M super-block (sb) into out[:256]. Layout (56 bytes):
// qs[32] (low 8 bits of each iq1sGrid index), qh[16] (per 8-element group, a nibble: the index's high 3
// bits and the delta's sign in bit 3; low nibble first), scales[8] as four little-endian u16s. Their top
// nibbles, first u16 lowest, assemble the f16 super-scale d; below that, each u16 holds four 3-bit
// scales, two per 32-element sub-block (one per 16 elements): dl = d·(2s+1). value = dl·(grid ±
// iq1Delta). Mirrors ggml's dequantize_row_iq1_m.
func dequantIQ1MBlock(raw []byte, sb int, out []float32) {
	base := sb * 56
	qs := raw[base : base+32]
	qh := raw[base+32 : base+48]
	var sc [4]uint16
	for i := range 4 {
		sc[i] = binary.LittleEndian.Uint16(raw[base+48+2*i:])
	}
	d := half.ToF32(sc[0]>>12 | (sc[1]>>8)&0x00F0 | (sc[2]>>4)&0x0F00 | sc[3]&0xF000)
	out = out[:256:256]
	for ib := range 8 {
		shift := 6 * (ib % 2)
		dl := [2]float32{
			d * float32(2*((sc[ib/2]>>shift)&7)+1),
			d * float32(2*((sc[ib/2]>>(shift+3))&7)+1),
		}
		for l := range 4 {
			nib := qh[2*ib+l/2] >> (4 * (l % 2))
			idx := int(qs[4*ib+l]) | int(nib&7)<<8
			delta := float32(iq1Delta)
			if nib&8 != 0 {
				delta = -iq1Delta
			}
			g := iq1sGrid[idx*8 : idx*8+8]
			o := out[32*ib+8*l : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = dl[l/2] * (float32(g[j]) + delta)
			}
		}
	}
}

// tritAt returns trit n (0 for the first) of a TQ1_0 byte, as -1, 0 or 1. The byte stores its trits as a
// fixed-point fraction of 243: multiplying by 3^n modulo 256 shifts trit n to the top, and ·3>>8 reads it.
func tritAt(b byte, n int) float32 {
	q := b * [5]byte{1, 3, 9, 27, 81}[n]
	return float32(int(uint16(q)*3>>8) - 1)
}

// dequantTQ1_0Block dequantizes one 256-element TQ1_0 super-block (sb) into out[:256]. Layout (54 bytes):
// qs[48] (5 trits a byte), qh[4] (4 trits a byte), d (f16) last. Elements run trit-major within each
// group: qs[0:32] give elements 32n+m (trit n of byte m), qs[32:48] give 160+16n+m, and qh gives 240+4n+j.
// value = trit·d. Mirrors ggml's dequantize_row_tq1_0.
func dequantTQ1_0Block(raw []byte, sb int, out []float32) {
	base := sb * 54
	qs := raw[base : base+48]
	qh := raw[base+48 : base+52]
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base+52:]))
	out = out[:256:256]
	for n := range 5 {
		for m := range 32 {
			out[32*n+m] = tritAt(qs[m], n) * d
		}
		for m := range 16 {
			out[160+16*n+m] = tritAt(qs[32+m], n) * d
		}
	}
	for n := range 4 {
		for j := range 4 {
			out[240+4*n+j] = tritAt(qh[j], n) * d
		}
	}
}

// dequantTQ2_0Block dequantizes one 256-element TQ2_0 super-block (sb) into out[:256]. Layout (66 bytes):
// qs[64] (four 2-bit codes a byte), d (f16) last. In each 32-byte half, bits 2l..2l+1 of byte m are
// element 128h+32l+m; value = (code−1)·d. Mirrors ggml's dequantize_row_tq2_0.
func dequantTQ2_0Block(raw []byte, sb int, out []float32) {
	base := sb * 66
	qs := raw[base : base+64]
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base+64:]))
	out = out[:256:256]
	for h := range 2 {
		for l := range 4 {
			for m := range 32 {
				out[128*h+32*l+m] = float32(int(qs[32*h+m]>>(2*l)&3)-1) * d
			}
		}
	}
}

// signedMul returns db·g, negated when bit j of signs is set. g is a sign-free grid magnitude, so XORing
// the sign bit is IEEE-754-exact negation, bit-identical to ggml's multiply by -1.
func signedMul(db float32, g int8, signs byte, j int) float32 {
	return math.Float32frombits(math.Float32bits(db*float32(g)) ^ uint32((signs>>j)&1)<<31)
}

// dequantIQ2XXSBlock dequantizes one 256-element IQ2_XXS super-block (sb) into out[:256]. Layout
// (66 bytes): d (f16), then per 32-element sub-block two little-endian u32s: the first holds four
// iq2xxsGrid indices (one byte each, 8 elements each), the second four 7-bit ksignsIQ2XS indices
// (bits 0, 7, 14, 21) and a 4-bit scale (bits 28..31): db = d·(0.5+scale)·0.25. Mirrors ggml's
// dequantize_row_iq2_xxs.
func dequantIQ2XXSBlock(raw []byte, sb int, out []float32) {
	base := sb * 66
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	out = out[:256:256]
	for ib := range 8 {
		q := raw[base+2+8*ib : base+2+8*ib+8]
		aux := binary.LittleEndian.Uint32(q[4:])
		db := d * (0.5 + float32(aux>>28)) * 0.25
		for l := range 4 {
			g := iq2xxsGrid[int(q[l])*8 : int(q[l])*8+8]
			signs := ksignsIQ2XS[(aux>>(7*l))&127]
			o := out[32*ib+8*l : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = signedMul(db, g[j], signs, j)
			}
		}
	}
}

// dequantIQ2XSBlock dequantizes one 256-element IQ2_XS super-block (sb) into out[:256]. Layout
// (74 bytes): d (f16), qs[32] little-endian u16s (bits 0..8 an iq2xsGrid index, bits 9..15 a
// ksignsIQ2XS index; 8 elements each), scales[8] (two 4-bit scales per 32-element sub-block, low
// nibble for its first 16 elements): db = d·(0.5+scale)·0.25. Mirrors ggml's dequantize_row_iq2_xs.
func dequantIQ2XSBlock(raw []byte, sb int, out []float32) {
	base := sb * 74
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	scales := raw[base+66 : base+74]
	out = out[:256:256]
	for ib := range 8 {
		db := [2]float32{
			d * (0.5 + float32(scales[ib]&0x0F)) * 0.25,
			d * (0.5 + float32(scales[ib]>>4)) * 0.25,
		}
		for l := range 4 {
			q := binary.LittleEndian.Uint16(raw[base+2+2*(4*ib+l):])
			idx := int(q & 511)
			g := iq2xsGrid[idx*8 : idx*8+8]
			signs := ksignsIQ2XS[q>>9]
			o := out[32*ib+8*l : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = signedMul(db[l/2], g[j], signs, j)
			}
		}
	}
}

// dequantIQ3XXSBlock dequantizes one 256-element IQ3_XXS super-block (sb) into out[:256]. Layout
// (98 bytes): d (f16), qs[64] (iq3xxsGrid indices, 4 elements each, 8 per 32-element sub-block), then
// one little-endian u32 per sub-block: four 7-bit ksignsIQ2XS indices (bits 0, 7, 14, 21), each
// signing 8 elements, and a 4-bit scale (bits 28..31): db = d·(0.5+scale)·0.5. Mirrors ggml's
// dequantize_row_iq3_xxs.
func dequantIQ3XXSBlock(raw []byte, sb int, out []float32) {
	base := sb * 98
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+66]
	out = out[:256:256]
	for ib := range 8 {
		aux := binary.LittleEndian.Uint32(raw[base+66+4*ib:])
		db := d * (0.5 + float32(aux>>28)) * 0.5
		for l := range 4 {
			signs := ksignsIQ2XS[(aux>>(7*l))&127]
			g1 := iq3xxsGrid[int(qs[8*ib+2*l])*4:][:4]
			g2 := iq3xxsGrid[int(qs[8*ib+2*l+1])*4:][:4]
			o := out[32*ib+8*l : 32*ib+8*l+8]
			for j := range 4 {
				o[j] = signedMul(db, g1[j], signs, j)
				o[j+4] = signedMul(db, g2[j], signs, j+4)
			}
		}
	}
}

// dequantIQ2SBlock dequantizes one 256-element IQ2_S super-block (sb) into
// out[:256]. Layout (82 bytes): d (f16), qs[32] (low 8 bits of each 8-wide grid
// index), signs[32] (per-element sign bits), qh[8] (high 2 bits of each index),
// scales[8] (4-bit sub-scales). The super-block is 16 sub-blocks of 16, each a
// 4-bit scale and two 8-wide codebook lookups (iq2sGrid, 1024×8); the per-element
// sign comes from the packed sign bits. Mirrors ggml's dequantize_row_iq2_s.
func dequantIQ2SBlock(raw []byte, sb int, out []float32) {
	base := sb * 82
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+34]
	signs := raw[base+34 : base+66]
	qh := raw[base+66 : base+74]
	scales := raw[base+74 : base+82]
	for sub := range 16 {
		sc := int((scales[sub/2] >> (4 * (sub & 1))) & 0x0F)
		db := d * (0.5 + float32(sc)) * 0.25
		for pair := range 2 {
			k := sub*2 + pair
			idx := int(qs[k]) | int((qh[k/4]>>(2*(k&3)))&3)<<8
			g := iq2sGrid[idx*8 : idx*8+8]
			sg := signs[k]
			o := out[sub*16+pair*8:]
			for j := range 8 {
				// Branchless: iq2sGrid is documented sign-free magnitudes (embed/iq_grids.go),
				// so v is always >=0 here — XORing the sign bit into the float32 bits is
				// IEEE-754-exact negation, bit-identical to `if signBit { v = -v }`. See
				// TestDequantIQ2SBlock_branchlessIsBitIdentical.
				v := db * float32(g[j])
				signBit := uint32((sg>>j)&1) << 31
				o[j] = math.Float32frombits(math.Float32bits(v) ^ signBit)
			}
		}
	}
}

// dequantIQ3SBlock dequantizes one 256-element IQ3_S super-block (sb) into
// out[:256]. Layout (110 bytes): d (f16), qs[64] (low 8 bits of each 4-wide grid
// index), qh[8] (1 high bit per index), signs[32] (per-element sign bits),
// scales[4] (4-bit sub-scales). 8 sub-blocks of 32, each a 4-bit scale and eight
// 4-wide codebook lookups (iq3sGrid, 512×4); the sign comes from the packed sign
// bits. Mirrors ggml's dequantize_row_iq3_s.
func dequantIQ3SBlock(raw []byte, sb int, out []float32) {
	base := sb * 110
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	qs := raw[base+2 : base+66]
	qh := raw[base+66 : base+74]
	signs := raw[base+74 : base+106]
	scales := raw[base+106 : base+110]
	// Restructured from a flat 256-iteration loop over p (audit note: db only takes
	// 8 distinct values and idx only 64, so the flat form recomputed each 8x/4x more
	// often than needed). No reduction here — every out[p] is an independent lookup,
	// so nesting the loop differently changes nothing about any single output's value.
	for sub := range 8 {
		sc := int((scales[sub/2] >> (4 * (sub & 1))) & 0x0F)
		db := d * float32(1+2*sc)
		for gridChunk := range 8 { // 8 grid chunks of 4 elems = 32 elems/sub-block
			m := sub*8 + gridChunk
			idx := int(qs[m]) | int((qh[m/8]>>(m&7))&1)<<8
			grid := iq3sGrid[idx*4 : idx*4+4]
			pBase := sub*32 + gridChunk*4
			sg := signs[pBase/8] // pBase is a multiple of 4 within an 8-aligned byte; loop-invariant across i
			for i := range 4 {
				// Branchless: iq3sGrid is documented sign-free magnitudes, so v>=0 here —
				// same bit-identity argument as IQ2_S above.
				v := db * float32(grid[i])
				signBit := uint32((sg>>((pBase&7)+i))&1) << 31
				out[pBase+i] = math.Float32frombits(math.Float32bits(v) ^ signBit)
			}
		}
	}
}

// q4kBlockScales reads a Q4_K super-block's prologue: dmin, and for each of its eight 32-weight sub-blocks the
// multiplier d·scale (one float32 product, as dequantQ4KBlockScalar computes it) and the 6-bit min as a float32.
func q4kBlockScales(raw []byte, base int) (mul, mins [8]float32, dmin float32) {
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	dmin = half.ToF32(binary.LittleEndian.Uint16(raw[base+2:]))
	scales := raw[base+4 : base+16]
	for j := range 8 {
		sc, m := q4kScaleMin(j, scales)
		mul[j], mins[j] = d*float32(sc), float32(m)
	}
	return mul, mins, dmin
}

// dequantQ4KBlockScalar dequantizes one 256-element Q4_K super-block (sb) into out[:256]: the portable body, and the
// oracle the vector kernels behind dequantQ4KBlock are held to bit for bit (TestDequantQ4KBlock_matchesScalar).
// Layout (144 bytes): d (f16), dmin (f16), scales[12] (6-bit scales+mins, packed),
// qs[128] (4-bit quants). Mirrors ggml's dequantize_row_q4_K: y = d·scale·q −
// dmin·min, with scale/min unpacked by get_scale_min_k4.
//
// The operations differ by architecture. Go's arm64 code multiplies d·scale by q and then subtracts dmin·min in one
// fused operation; its amd64 code computes dmin·min first and subtracts it. For finite inputs the weights are the
// same either way, because every product here is exact in float32 (an 11-bit half-float significand times a 6-bit
// and a 4-bit integer); the forms differ only in which NaN a non-finite d or dmin propagates. A kernel reproduces its
// own architecture's order.
func dequantQ4KBlockScalar(raw []byte, sb int, out []float32) {
	base := sb * 144
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	dmin := half.ToF32(binary.LittleEndian.Uint16(raw[base+2:]))
	scales := raw[base+4 : base+16]
	qs := raw[base+16 : base+144]
	// Direct index (base2+l) instead of an accumulated yi counter, PLUS reslicing
	// out to a constant length/cap — same fix and same verification method as
	// dequantQ5KBlock/dequantQ2KBlock/dequantQ3KBlock (missed in the first pass;
	// found by checking every dequant*Block for the same yi pattern afterward).
	out = out[:256:256]
	for j := range 4 { // four 64-element groups
		is := 2 * j
		sc1, m1 := q4kScaleMin(is+0, scales)
		sc2, m2 := q4kScaleMin(is+1, scales)
		d1, off1 := d*float32(sc1), dmin*float32(m1)
		d2, off2 := d*float32(sc2), dmin*float32(m2)
		q := qs[j*32 : j*32+32]
		base2 := j * 64
		for l := range 32 {
			out[base2+l] = d1*float32(q[l]&0x0F) - off1
		}
		for l := range 32 {
			out[base2+32+l] = d2*float32(q[l]>>4) - off2
		}
	}
}

// q4kScaleMin unpacks the j-th 6-bit scale and min from a Q4_K/Q5_K super-block's
// 12-byte scales array (ggml's get_scale_min_k4).
func q4kScaleMin(j int, q []byte) (scale, min uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	scale = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4)
	min = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
	return scale, min
}

// dequantQ5KBlock dequantizes one 256-element Q5_K super-block (sb) into out[:256].
// Layout (176 bytes): d (f16), dmin (f16), scales[12] (6-bit scales+mins, same
// packing as Q4_K), qh[32] (the 5th/high bit per element), qs[128] (low 4 bits).
// Mirrors ggml's dequantize_row_q5_K: y = d·sc·q − dmin·m with q a 5-bit code
// (low nibble | high bit << 4). The high bit for each 32-wide half is selected by
// a mask that walks the qh byte two bits at a time across the four 64-elem groups.
func dequantQ5KBlock(raw []byte, sb int, out []float32) {
	base := sb * 176
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base:]))
	dmin := half.ToF32(binary.LittleEndian.Uint16(raw[base+2:]))
	scales := raw[base+4 : base+16]
	qh := raw[base+16 : base+48]
	qs := raw[base+48 : base+176]
	u1, u2 := byte(1), byte(2)
	// Direct index (base2+l) instead of an accumulated yi counter, PLUS reslicing
	// out to a constant length/cap: yi was a plain running total, which BCE cannot
	// bound against len(out) at all; a direct j*64+l index is closer but the prove
	// pass still can't combine "j<4" and "l<32" into "j*64+l<256" on its own — it
	// needs len(out) itself to be the literal constant 256, which this reslice
	// gives it (confirmed via -gcflags="-d=ssa/check_bce/debug=1": the out[...]
	// checks are gone only with both changes together). Panics if out is shorter
	// than 256, same as an out-of-bounds write would have anyway.
	out = out[:256:256]
	for j := range 4 { // four 64-element groups
		is := 2 * j
		sc1, m1 := q4kScaleMin(is+0, scales)
		sc2, m2 := q4kScaleMin(is+1, scales)
		d1, off1 := d*float32(sc1), dmin*float32(m1)
		d2, off2 := d*float32(sc2), dmin*float32(m2)
		ql := qs[j*32 : j*32+32]
		base2 := j * 64
		for l := range 32 {
			var h float32
			if qh[l]&u1 != 0 {
				h = 16
			}
			out[base2+l] = d1*(float32(ql[l]&0x0F)+h) - off1
		}
		for l := range 32 {
			var h float32
			if qh[l]&u2 != 0 {
				h = 16
			}
			out[base2+32+l] = d2*(float32(ql[l]>>4)+h) - off2
		}
		u1 <<= 2
		u2 <<= 2
	}
}

// dequantQ2KBlock dequantizes one 256-element Q2_K super-block (sb) into out[:256].
// Layout (84 bytes): scales[16] (each byte a 4-bit scale in the low nibble and a
// 4-bit min in the high nibble), qs[64] (2-bit quants), d (f16 super-scale), dmin
// (f16 super-min). Mirrors ggml's dequantize_row_q2_K: y = d·scale·q2 − dmin·min,
// q2 the 2-bit code. No high-bit mask (unlike Q3_K) — the coarsest K-quant.
func dequantQ2KBlock(raw []byte, sb int, out []float32) {
	base := sb * 84
	scales := raw[base : base+16]
	qs := raw[base+16 : base+80]
	d := half.ToF32(binary.LittleEndian.Uint16(raw[base+80:]))
	dmin := half.ToF32(binary.LittleEndian.Uint16(raw[base+82:]))

	is := 0
	// Direct index (base+l / base+16+l) instead of an accumulated yi counter,
	// PLUS reslicing out to a constant length/cap — same reasoning and same
	// verification method as dequantQ5KBlock: BCE cannot combine n<2 and g<4 into
	// "n*128+g*32+l<256" from range bounds alone, only once len(out) itself is
	// the literal constant 256.
	out = out[:256:256]
	for n := range 2 { // two 128-element halves
		qb := n * 32 // qs advances by 32 each half
		shift := uint(0)
		for g := range 4 {
			base := n*128 + g*32
			sc := scales[is]
			is++
			dl, ml := d*float32(sc&0x0F), dmin*float32(sc>>4)
			for l := range 16 {
				out[base+l] = dl*float32((qs[qb+l]>>shift)&3) - ml
			}
			sc = scales[is]
			is++
			dl, ml = d*float32(sc&0x0F), dmin*float32(sc>>4)
			for l := range 16 {
				out[base+16+l] = dl*float32((qs[qb+l+16]>>shift)&3) - ml
			}
			shift += 2
		}
	}
}

// dequantQ3KBlock dequantizes one 256-element Q3_K super-block (sb) into out[:256].
// Layout (110 bytes): hmask[32] (the 3rd/high bit per element), qs[64] (low 2
// bits), scales[12] (16 six-bit sub-block scales, bit-packed), d (f16). Mirrors
// ggml's dequantize_row_q3_K: the 12 scale bytes are unpacked (the aux dance) into
// 16 int8 scales recentered by −32, and each element is a 2-bit code lifted to
// [−4,3] by the hmask bit: y = d·scale·(q2 − (hmask_bit ? 0 : 4)).
func dequantQ3KBlock(raw []byte, sb int, out []float32) {
	const (
		kmask1 = 0x03030303
		kmask2 = 0x0f0f0f0f
	)
	base := sb * 110
	hm := raw[base : base+32]
	q := raw[base+32 : base+96]
	scRaw := raw[base+96 : base+108]
	dAll := half.ToF32(binary.LittleEndian.Uint16(raw[base+108:]))

	// Unpack the 16 six-bit sub-block scales: the 12 packed bytes are read as three
	// little-endian uint32s, recombined (ggml's bit dance), and laid back down as a
	// 16-byte int8 buffer. Each scale is recentered by −32 at use.
	a0 := binary.LittleEndian.Uint32(scRaw[0:])
	a1 := binary.LittleEndian.Uint32(scRaw[4:])
	tmp := binary.LittleEndian.Uint32(scRaw[8:])
	scaleWords := [4]uint32{
		(a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
		(a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
		((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
		((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
	}
	var sc [16]int8
	for i, v := range scaleWords {
		sc[4*i+0] = int8(v)
		sc[4*i+1] = int8(v >> 8)
		sc[4*i+2] = int8(v >> 16)
		sc[4*i+3] = int8(v >> 24)
	}

	is := 0
	m := byte(1)
	// Direct index (outBase+l / outBase+16+l) instead of an accumulated yi
	// counter, PLUS reslicing out to a constant length/cap — same reasoning and
	// verification as dequantQ5KBlock/dequantQ2KBlock. Named outBase, not base,
	// to avoid shadowing this function's raw-offset `base` above (unused past
	// this point, but shadowing it here was needlessly confusing to read).
	out = out[:256:256]
	for n := range 2 { // two 128-element halves
		qb := n * 32 // q advances by 32 each half
		shift := uint(0)
		for g := range 4 {
			outBase := n*128 + g*32
			dl := dAll * float32(int(sc[is])-32)
			is++
			for l := range 16 {
				var sub float32 = 4
				if hm[l]&m != 0 {
					sub = 0
				}
				out[outBase+l] = dl * (float32((q[qb+l]>>shift)&3) - sub)
			}
			dl = dAll * float32(int(sc[is])-32)
			is++
			for l := range 16 {
				var sub float32 = 4
				if hm[l+16]&m != 0 {
					sub = 0
				}
				out[outBase+16+l] = dl * (float32((q[qb+l+16]>>shift)&3) - sub)
			}
			shift += 2
			m <<= 1
		}
	}
}
