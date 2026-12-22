package linalg

import (
	"fmt"
	"math"

	"github.com/townsendmerino/aikit/v2/internal/ggmltab"
	"github.com/townsendmerino/aikit/v2/internal/half"
	"github.com/townsendmerino/aikit/v2/linalg/internal/shape"
)

// Native GGUF kinds: low-bit ggml block formats (Q2_0, MXFP4, NVFP4, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S, IQ4_NL, IQ4_XS) kept as the file's bytes and multiplied without a re-quantization. Activations stay f32.
//
// The arithmetic is defined by a reference, and every kernel for these kinds, scalar or SIMD, must be bit-identical
// to it: dequantize weight row n with ggml's formula for its type (dequantize_row_<type> in ggml-quants.c, held
// bit-exact against gguf-py by testdata/iq_dequant_golden.json), then dst[m, n] = dotLanes8(row, a[m]) · outScale.
// The scalar kernel here is that reference: it dequantizes one row into scratch and reuses it across the M
// activation rows.
//
// outScale is a per-matrix multiplier on the output, which is how llama.cpp applies a GGUF `.scale` tensor (one
// value per tensor, or per expert of a 3-D expert tensor). 1 means none.

// ggmlFormat is one native GGUF kind's block layout and its block dequantizer.
type ggmlFormat struct {
	kind       Kind
	code       uint8 // the WeightMat's kqKind
	blockElems int
	blockBytes int
	dequant    func(blk []byte, out []float32) // one block into out[:blockElems]
}

// The kqKind codes of the native GGUF kinds; the K-quant kinds use 4, 5 and 6.
const (
	kqQ2_0 uint8 = 7 + iota
	kqMXFP4
	kqNVFP4
	kqIQ1S
	kqIQ1M
	kqIQ2XXS
	kqIQ2XS
	kqIQ2S
	kqIQ3XXS
	kqIQ3S
	kqIQ4NL
	kqIQ4XS
)

var ggmlFormats = [...]ggmlFormat{
	{KindQ2_0, kqQ2_0, 64, 18, dequantQ2_0Blk},
	{KindMXFP4, kqMXFP4, 32, 17, dequantMXFP4Blk},
	{KindNVFP4, kqNVFP4, 64, 36, dequantNVFP4Blk},
	{KindIQ1S, kqIQ1S, 256, 50, dequantIQ1SBlk},
	{KindIQ1M, kqIQ1M, 256, 56, dequantIQ1MBlk},
	{KindIQ2XXS, kqIQ2XXS, 256, 66, dequantIQ2XXSBlk},
	{KindIQ2XS, kqIQ2XS, 256, 74, dequantIQ2XSBlk},
	{KindIQ2S, kqIQ2S, 256, 82, dequantIQ2SBlk},
	{KindIQ3XXS, kqIQ3XXS, 256, 98, dequantIQ3XXSBlk},
	{KindIQ3S, kqIQ3S, 256, 110, dequantIQ3SBlk},
	{KindIQ4NL, kqIQ4NL, 32, 18, dequantIQ4NLBlk},
	{KindIQ4XS, kqIQ4XS, 256, 136, dequantIQ4XSBlk},
}

func ggmlFormatOfKind(k Kind) *ggmlFormat {
	for i := range ggmlFormats {
		if ggmlFormats[i].kind == k {
			return &ggmlFormats[i]
		}
	}
	return nil
}

// ggmlFormatOf returns the native GGUF format of kqKind code, or nil for a K-quant code.
func ggmlFormatOf(code uint8) *ggmlFormat {
	if code < kqQ2_0 || int(code-kqQ2_0) >= len(ggmlFormats) {
		return nil
	}
	return &ggmlFormats[code-kqQ2_0]
}

// IsGGMLKind reports whether k is a native GGUF kind (one WrapGGML takes).
func IsGGMLKind(k Kind) bool { return ggmlFormatOfKind(k) != nil }

// GGMLRowBytes is the storage one row of cols weights of native GGUF kind k occupies. ok is false when k is not a
// native GGUF kind or cols is not a positive multiple of its block size.
func GGMLRowBytes(k Kind, cols int) (n int, ok bool) {
	f := ggmlFormatOfKind(k)
	if f == nil || cols <= 0 || cols%f.blockElems != 0 {
		return 0, false
	}
	return cols / f.blockElems * f.blockBytes, true
}

// WrapGGML wraps rows×cols weights already in the block layout of native GGUF kind k WITHOUT copying: raw may point
// into an mmap'd file, and the caller keeps it alive. outScale multiplies every output (and every Row value); pass 1
// for none. It must be finite and nonzero.
func WrapGGML(k Kind, raw []byte, rows, cols int, outScale float32) (WeightMat, error) {
	f := ggmlFormatOfKind(k)
	if f == nil {
		return WeightMat{}, fmt.Errorf("linalg: WrapGGML: %q is not a native GGUF kind", k)
	}
	rb, ok := GGMLRowBytes(k, cols)
	if rows <= 0 || !ok {
		return WeightMat{}, fmt.Errorf("linalg: WrapGGML(%s): shape %dx%d (cols must be a positive multiple of %d)", k, rows, cols, f.blockElems)
	}
	if want := shape.Mul(rows, rb); len(raw) != want {
		return WeightMat{}, fmt.Errorf("linalg: WrapGGML(%s): %d bytes for %dx%d, want %d", k, len(raw), rows, cols, want)
	}
	if outScale == 0 || math.IsNaN(float64(outScale)) || math.IsInf(float64(outScale), 0) {
		return WeightMat{}, fmt.Errorf("linalg: WrapGGML(%s): output scale %v", k, outScale)
	}
	w := WeightMat{kq: raw, kqKind: f.code, rows: rows, cols: cols}
	if outScale != 1 {
		w.scales = []float32{outScale} // a native kind's one output scale lives in scales (ggmlScale), so the struct keeps its fields
	}
	return w, nil
}

// ggmlScale is a native GGUF weight's output scale: scales[0] when WrapGGML was given one, else 1.
func (w *WeightMat) ggmlScale() float32 {
	if len(w.scales) == 1 {
		return w.scales[0]
	}
	return 1
}

// GGML returns a native GGUF weight's kind, its blocks (aliased) and its output scale; ok is false for any other
// kind. For a consumer's GPU export or serializer.
func (w *WeightMat) GGML() (k Kind, raw []byte, outScale float32, ok bool) {
	f := ggmlFormatOf(w.kqKind)
	if w.kq == nil || f == nil {
		return KindNone, nil, 0, false
	}
	return f.kind, w.kq, w.ggmlScale(), true
}

// dequantGGMLRow dequantizes one row (cols weights) of format f into dst[:cols].
func dequantGGMLRow(f *ggmlFormat, row []byte, cols int, dst []float32) {
	for b := range cols / f.blockElems {
		f.dequant(row[b*f.blockBytes:(b+1)*f.blockBytes], dst[b*f.blockElems:(b+1)*f.blockElems])
	}
}

// ggmlRow is Row for the native GGUF kinds: the dequantized row times the output scale.
func (w *WeightMat) ggmlRow(f *ggmlFormat, i int, dst []float32) {
	rb := w.cols / f.blockElems * f.blockBytes
	dequantGGMLRow(f, w.kq[i*rb:(i+1)*rb], w.cols, dst)
	if s := w.ggmlScale(); s != 1 {
		for k := range dst[:w.cols] {
			dst[k] *= s
		}
	}
}

// matmulGGML computes dst[M, N] = a[M, K] · W[N, K]ᵀ · s for native GGUF weights (raw: N rows of f's blocks),
// with f32 activations. Columns fan out over the workspace. For M = 1, arches with a fused row-dot kernel
// multiply each row in registers without a scratch buffer; otherwise each worker dequantizes one weight row
// into scratch and reuses it across the M activation rows.
func matmulGGML(ws *Workspace, f *ggmlFormat, a []float32, raw []byte, dst []float32, M, K, N int, s float32) {
	shape.RequireLen("matmulGGML", "a", len(a), shape.Mul(M, K))
	shape.RequireLen("matmulGGML", "dst", len(dst), shape.Mul(M, N))
	if ws == nil {
		ws = new(Workspace)
	}
	rb := K / f.blockElems * f.blockBytes
	if M == 1 && ggmlHasDotSpan(f.code) {
		aRow := a[:K]
		if N*K < ws.thr() || N < 2 {
			ggmlDotSpan(f.code, raw, rb, aRow, dst, 0, N, s)
			return
		}
		ws.parallel(N, func(n0, n1 int) {
			ggmlDotSpan(f.code, raw, rb, aRow, dst, n0, n1, s)
		})
		return
	}
	if M*N*K < ws.thr() || N < 2 {
		deq := ws.deqBuf(K)
		for n := range N {
			dequantGGMLRow(f, raw[n*rb:(n+1)*rb], K, deq)
			for m := range M {
				dst[m*N+n] = dotLanes8(deq, a[m*K:m*K+K]) * s
			}
		}
		return
	}
	ws.parallel(N, func(n0, n1 int) {
		deq := q8SpanScratchGet(K)
		d := *deq
		for n := n0; n < n1; n++ {
			dequantGGMLRow(f, raw[n*rb:(n+1)*rb], K, d)
			for m := range M {
				dst[m*N+n] = dotLanes8(d, a[m*K:m*K+K]) * s
			}
		}
		q8SpanScratchPut(deq)
	})
}

// dotLanes8 is the f32 dot of the native GGUF kinds' reference, in a fixed order an 8-wide or 2×4-wide vector kernel
// can reproduce: element k accumulates into lane k mod 8 in increasing k, each product rounded to f32 before the add
// (the conversion forbids a fused multiply-add), and the lanes reduce as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)).
// len(w) must be a multiple of 8 and len(a) >= len(w); every native kind's block size is.
func dotLanes8(w, a []float32) float32 {
	if len(w) == 0 {
		return 0
	}
	return dotLanes8Arch(w, a)
}

func dotLanes8Scalar(w, a []float32) float32 {
	a = a[:len(w)]
	var l0, l1, l2, l3, l4, l5, l6, l7 float32
	for k := 0; k+8 <= len(w); k += 8 {
		wk, ak := w[k:k+8:k+8], a[k:k+8:k+8]
		l0 += float32(wk[0] * ak[0])
		l1 += float32(wk[1] * ak[1])
		l2 += float32(wk[2] * ak[2])
		l3 += float32(wk[3] * ak[3])
		l4 += float32(wk[4] * ak[4])
		l5 += float32(wk[5] * ak[5])
		l6 += float32(wk[6] * ak[6])
		l7 += float32(wk[7] * ak[7])
	}
	return ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))
}

// The block dequantizers below follow ggml's dequantize_row_<type> formula for formula, in float32, so each value is
// bit-identical to ggml's (TestGGMLNative_rowMatchesGolden). embed's GGUF reader has its own copies, which the
// real-checkpoint gate holds equal to these.

// q2_0Values maps a Q2_0 code to its level: 00, 01, 10, 11 are -1, 0, +1, +2.
var q2_0Values = [4]float32{-1, 0, 1, 2}

// dequantQ2_0Blk: d (f16), then 16 bytes of four 2-bit codes each, low bits first; value = (code-1)·d.
func dequantQ2_0Blk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	qs := blk[2:18:18]
	out = out[:64:64]
	for i, q := range qs {
		o := out[4*i : 4*i+4 : 4*i+4]
		o[0] = q2_0Values[q&3] * d
		o[1] = q2_0Values[q>>2&3] * d
		o[2] = q2_0Values[q>>4&3] * d
		o[3] = q2_0Values[q>>6] * d
	}
}

// dequantMXFP4Blk: an e8m0 scale, then 16 bytes holding element j in the low nibble and j+16 in the high one.
func dequantMXFP4Blk(blk []byte, out []float32) {
	d := ggmltab.E8M0ToF32Half(blk[0])
	qs := blk[1:17:17]
	out = out[:32:32]
	for j := range 16 {
		out[j] = float32(ggmltab.E2M1Doubled[qs[j]&0x0F]) * d
		out[j+16] = float32(ggmltab.E2M1Doubled[qs[j]>>4]) * d
	}
}

// dequantNVFP4Blk: four ue4m3 sub-block scales, then 8 bytes per 16-element sub-block, byte j holding element j in
// its low nibble and j+8 in its high one.
func dequantNVFP4Blk(blk []byte, out []float32) {
	out = out[:64:64]
	for s := range 4 {
		d := ggmltab.UE4M3ToF32Half(blk[s])
		qs := blk[4+8*s : 12+8*s : 12+8*s]
		o := out[16*s : 16*s+16 : 16*s+16]
		for j := range 8 {
			o[j] = float32(ggmltab.E2M1Doubled[qs[j]&0x0F]) * d
			o[j+8] = float32(ggmltab.E2M1Doubled[qs[j]>>4]) * d
		}
	}
}

// dequantIQ1SBlk: d (f16), qs[32] (low 8 bits of each 8-wide grid index), then one u16 per 32-element sub-block: the
// index high bits (3 per index), a 3-bit scale (dl = d·(2s+1)) and the delta's sign; value = dl·(grid ± delta).
func dequantIQ1SBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	qs := blk[2:34:34]
	out = out[:256:256]
	for ib := range 8 {
		qh := u16le(blk[34+2*ib:])
		dl := d * float32(2*((qh>>12)&7)+1)
		delta := float32(ggmltab.IQ1Delta)
		if qh&0x8000 != 0 {
			delta = -ggmltab.IQ1Delta
		}
		for l := range 4 {
			idx := int(qs[4*ib+l]) | int((qh>>(3*l))&7)<<8
			g := ggmltab.IQ1SGrid[idx*8 : idx*8+8 : idx*8+8]
			o := out[32*ib+8*l : 32*ib+8*l+8 : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = dl * (float32(g[j]) + delta)
			}
		}
	}
}

// signedGrid is db·g negated when bit j of signs is set. g is a sign-free grid magnitude, so flipping the sign bit is
// IEEE-754-exact negation, bit-identical to ggml's multiply by -1.
func signedGrid(db float32, g int8, signs byte, j int) float32 {
	return math.Float32frombits(math.Float32bits(db*float32(g)) ^ uint32((signs>>j)&1)<<31)
}

// dequantIQ2XXSBlk: d (f16), then per 32-element sub-block two u32s: four grid indices (a byte each), and four 7-bit
// sign indices (bits 0, 7, 14, 21) with a 4-bit scale (bits 28..31): db = d·(0.5+scale)·0.25.
func dequantIQ2XXSBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	out = out[:256:256]
	for ib := range 8 {
		q := blk[2+8*ib : 10+8*ib : 10+8*ib]
		aux := uint32(q[4]) | uint32(q[5])<<8 | uint32(q[6])<<16 | uint32(q[7])<<24
		db := d * (0.5 + float32(aux>>28)) * 0.25
		for l := range 4 {
			g := ggmltab.IQ2XXSGrid[int(q[l])*8 : int(q[l])*8+8 : int(q[l])*8+8]
			signs := ggmltab.KSignsIQ2XS[(aux>>(7*l))&127]
			o := out[32*ib+8*l : 32*ib+8*l+8 : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = signedGrid(db, g[j], signs, j)
			}
		}
	}
}

// dequantIQ2XSBlk: d (f16), 32 u16s (bits 0..8 a grid index, bits 9..15 a sign index), then 8 bytes of two 4-bit
// scales per 32-element sub-block, the low nibble for its first 16 elements: db = d·(0.5+scale)·0.25.
func dequantIQ2XSBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	scales := blk[66:74:74]
	out = out[:256:256]
	for ib := range 8 {
		db := [2]float32{
			d * (0.5 + float32(scales[ib]&0x0F)) * 0.25,
			d * (0.5 + float32(scales[ib]>>4)) * 0.25,
		}
		for l := range 4 {
			q := u16le(blk[2+2*(4*ib+l):])
			idx := int(q & 511)
			g := ggmltab.IQ2XSGrid[idx*8 : idx*8+8 : idx*8+8]
			signs := ggmltab.KSignsIQ2XS[q>>9]
			o := out[32*ib+8*l : 32*ib+8*l+8 : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = signedGrid(db[l/2], g[j], signs, j)
			}
		}
	}
}

// dequantIQ2SBlk: d (f16), qs[32] (low 8 bits of each grid index), signs[32] (a bit per element), qh[8] (the high 2
// bits of each index), scales[8] (two 4-bit scales per 32-element sub-block): db = d·(0.5+scale)·0.25.
func dequantIQ2SBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	qs, signs, qh, scales := blk[2:34:34], blk[34:66:66], blk[66:74:74], blk[74:82:82]
	out = out[:256:256]
	for ib := range 8 {
		db := [2]float32{
			d * (0.5 + float32(scales[ib]&0x0F)) * 0.25,
			d * (0.5 + float32(scales[ib]>>4)) * 0.25,
		}
		for l := range 4 {
			k := 4*ib + l
			idx := int(qs[k]) | int((qh[ib]>>(2*l))&3)<<8
			g := ggmltab.IQ2SGrid[idx*8 : idx*8+8 : idx*8+8]
			o := out[8*k : 8*k+8 : 8*k+8]
			for j := range 8 {
				o[j] = signedGrid(db[l/2], g[j], signs[k], j)
			}
		}
	}
}

// dequantIQ1MBlk: qs[32] (low 8 bits of each 8-wide grid index), qh[16] (per 8-element group, a nibble: low 3 bits are
// the index's high bits, bit 3 the delta's sign), scales[8] as four u16s whose top nibbles assemble the f16 super-scale
// d and whose low 12 bits hold four 3-bit scales (two per 32-element sub-block): dl = d·(2s+1), value = dl·(grid ± delta).
func dequantIQ1MBlk(blk []byte, out []float32) {
	qs, qh := blk[0:32:32], blk[32:48:48]
	sc0, sc1, sc2, sc3 := u16le(blk[48:]), u16le(blk[50:]), u16le(blk[52:]), u16le(blk[54:])
	sc := [4]uint16{sc0, sc1, sc2, sc3}
	d := half.ToF32(sc0>>12 | (sc1>>8)&0x00F0 | (sc2>>4)&0x0F00 | sc3&0xF000)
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
			delta := float32(ggmltab.IQ1Delta)
			if nib&8 != 0 {
				delta = -ggmltab.IQ1Delta
			}
			g := ggmltab.IQ1SGrid[idx*8 : idx*8+8 : idx*8+8]
			o := out[32*ib+8*l : 32*ib+8*l+8 : 32*ib+8*l+8]
			for j := range 8 {
				o[j] = dl[l/2] * (float32(g[j]) + delta)
			}
		}
	}
}

// dequantIQ3XXSBlk: d (f16), qs[64] (4-wide grid indices, 8 per 32-element sub-block), then one u32 per sub-block:
// four 7-bit sign indices (bits 0, 7, 14, 21) and a 4-bit scale (bits 28..31): db = d·(0.5+scale)·0.5.
func dequantIQ3XXSBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	qs := blk[2:66:66]
	out = out[:256:256]
	for ib := range 8 {
		a := blk[66+4*ib : 70+4*ib : 70+4*ib]
		aux := uint32(a[0]) | uint32(a[1])<<8 | uint32(a[2])<<16 | uint32(a[3])<<24
		db := d * (0.5 + float32(aux>>28)) * 0.5
		for l := range 4 {
			signs := ggmltab.KSignsIQ2XS[(aux>>(7*l))&127]
			g1 := ggmltab.IQ3XXSGrid[int(qs[8*ib+2*l])*4 : int(qs[8*ib+2*l])*4+4 : int(qs[8*ib+2*l])*4+4]
			g2 := ggmltab.IQ3XXSGrid[int(qs[8*ib+2*l+1])*4 : int(qs[8*ib+2*l+1])*4+4 : int(qs[8*ib+2*l+1])*4+4]
			o := out[32*ib+8*l : 32*ib+8*l+8 : 32*ib+8*l+8]
			for j := range 4 {
				o[j] = signedGrid(db, g1[j], signs, j)
				o[j+4] = signedGrid(db, g2[j], signs, j+4)
			}
		}
	}
}

// dequantIQ3SBlk: d (f16), qs[64] (low 8 bits of each 4-wide grid index), qh[8] (1 high bit per index), signs[32]
// (a bit per element), scales[4] (one 4-bit scale per 32-element sub-block): db = d·(1+2·scale).
func dequantIQ3SBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	qs, qh, signs, scales := blk[2:66:66], blk[66:74:74], blk[74:106:106], blk[106:110:110]
	out = out[:256:256]
	for ib := range 8 {
		sc := int((scales[ib/2] >> (4 * (ib & 1))) & 0x0F)
		db := d * float32(1+2*sc)
		hb := qh[ib]
		for l := range 4 {
			idx0 := int(qs[8*ib+2*l]) | int((hb>>(2*l))&1)<<8
			idx1 := int(qs[8*ib+2*l+1]) | int((hb>>(2*l+1))&1)<<8
			g1 := ggmltab.IQ3SGrid[idx0*4 : idx0*4+4 : idx0*4+4]
			g2 := ggmltab.IQ3SGrid[idx1*4 : idx1*4+4 : idx1*4+4]
			sg := signs[4*ib+l]
			o := out[32*ib+8*l : 32*ib+8*l+8 : 32*ib+8*l+8]
			for j := range 4 {
				o[j] = signedGrid(db, g1[j], sg, j)
				o[j+4] = signedGrid(db, g2[j], sg, j+4)
			}
		}
	}
}

// dequantIQ4NLBlk: d (f16), then 16 bytes holding element j in the low nibble and j+16 in the high one; each nibble
// indexes KValuesIQ4NL: value = d·KValuesIQ4NL[code].
func dequantIQ4NLBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	qs := blk[2:18:18]
	out = out[:32:32]
	for j := range 16 {
		out[j] = d * float32(ggmltab.KValuesIQ4NL[qs[j]&0x0F])
		out[j+16] = d * float32(ggmltab.KValuesIQ4NL[qs[j]>>4])
	}
}

// dequantIQ4XSBlk: d (f16), scales_h (u16), scales_l[4], qs[128]. Eight 32-element sub-blocks, each with a 6-bit scale
// ls assembled from scales_l (low 4 bits) and scales_h (high 2 bits): dl = d·(ls-32); nibbles index KValuesIQ4NL.
func dequantIQ4XSBlk(blk []byte, out []float32) {
	d := half.ToF32(u16le(blk))
	scalesH := u16le(blk[2:])
	scalesL := blk[4:8:8]
	qs := blk[8:136:136]
	out = out[:256:256]
	for ib := range 8 {
		ls := int((scalesL[ib/2]>>(4*(ib&1)))&0x0F) | int((scalesH>>(2*ib))&3)<<4
		dl := d * float32(ls-32)
		q := qs[ib*16 : ib*16+16 : ib*16+16]
		o := out[ib*32 : ib*32+32 : ib*32+32]
		for j := range 16 {
			o[j] = dl * float32(ggmltab.KValuesIQ4NL[q[j]&0x0F])
			o[j+16] = dl * float32(ggmltab.KValuesIQ4NL[q[j]>>4])
		}
	}
}
