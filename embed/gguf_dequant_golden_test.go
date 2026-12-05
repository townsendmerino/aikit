package embed

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"testing"
)

// dequantGoldenCase is one type's case in testdata/iq_dequant_golden.json: raw blocks and gguf-py's
// dequantization of them. Regenerate with scripts/oracle/pin_iq_dequant.py.
type dequantGoldenCase struct {
	Type     string    `json:"type"`
	GGMLType uint32    `json:"ggml_type"`
	Elems    int       `json:"elems"`
	RawHex   string    `json:"raw_hex"`
	Expected []float32 `json:"expected"`
}

func loadDequantGolden(t *testing.T) []dequantGoldenCase {
	t.Helper()
	raw, err := os.ReadFile("../testdata/iq_dequant_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		Cases []dequantGoldenCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	if len(g.Cases) == 0 {
		t.Fatal("golden has no cases")
	}
	return g.Cases
}

func dequantGoldenCaseOf(t *testing.T, typ string) dequantGoldenCase {
	t.Helper()
	for _, c := range loadDequantGolden(t) {
		if c.Type == typ {
			return c
		}
	}
	t.Fatalf("golden has no %s case", typ)
	return dequantGoldenCase{}
}

// dequant runs the case's raw bytes through dequantRange, the path every tensor read takes.
func (c dequantGoldenCase) dequant(t *testing.T) []float32 {
	t.Helper()
	blk, err := hex.DecodeString(c.RawHex)
	if err != nil {
		t.Fatalf("decode raw_hex: %v", err)
	}
	bs, ok := ggmlBlockElems(c.GGMLType)
	if !ok {
		t.Fatalf("type %d (%s) not supported", c.GGMLType, c.Type)
	}
	if len(c.Expected) != c.Elems {
		t.Fatalf("%s: golden has %d values for %d elems", c.Type, len(c.Expected), c.Elems)
	}
	got := make([]float32, c.Elems)
	dequantRange(c.GGMLType, blk, 0, got, bs)
	return got
}

// firstMismatch returns the first index whose bits differ from the reference, or -1.
func (c dequantGoldenCase) firstMismatch(got []float32) int {
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(c.Expected[i]) {
			return i
		}
	}
	return -1
}

// TestIQDequant_matchesReference holds every GGUF codebook and FP4 dequantizer bit-exact against
// llama.cpp's gguf Python reference (gguf.quants.dequantize) on the committed raw blocks.
func TestIQDequant_matchesReference(t *testing.T) {
	for _, c := range loadDequantGolden(t) {
		t.Run(c.Type, func(t *testing.T) {
			got := c.dequant(t)
			if i := c.firstMismatch(got); i >= 0 {
				t.Fatalf("%s[%d] = %v (%#08x), want %v (%#08x)", c.Type, i,
					got[i], math.Float32bits(got[i]), c.Expected[i], math.Float32bits(c.Expected[i]))
			}
			t.Logf("%s: %d values bit-identical to the gguf reference", c.Type, c.Elems)
		})
	}
}

// oneTensorGGUF builds a GGUF v3 file holding one 1-D tensor "w" of ggml type typ with n elements and the
// given data section.
func oneTensorGGUF(typ uint32, n int, data []byte) []byte {
	var b bytes.Buffer
	le := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("GGUF")
	le(uint32(3)) // version
	le(uint64(1)) // tensor count
	le(uint64(0)) // KV count
	le(uint64(1))
	b.WriteString("w")
	le(uint32(1)) // n dims
	le(uint64(n))
	le(typ)
	le(uint64(0)) // offset
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(data)
	return b.Bytes()
}

// TestIQDequant_goldenThroughGGUF reads each golden case as a GGUF tensor, so each type's byte size and
// block size are checked along with its kernel, and a data section one byte short is refused.
func TestIQDequant_goldenThroughGGUF(t *testing.T) {
	for _, c := range loadDequantGolden(t) {
		t.Run(c.Type, func(t *testing.T) {
			raw, err := hex.DecodeString(c.RawHex)
			if err != nil {
				t.Fatalf("decode raw_hex: %v", err)
			}
			g, err := OpenGGUFBytes(oneTensorGGUF(c.GGMLType, c.Elems, raw))
			if err != nil {
				t.Fatalf("open: %v", err)
			}
			_, got, err := g.Tensor("w")
			if err != nil {
				t.Fatalf("Tensor: %v", err)
			}
			if i := c.firstMismatch(got); i >= 0 {
				t.Fatalf("%s[%d] = %v, want %v", c.Type, i, got[i], c.Expected[i])
			}
			short, err := OpenGGUFBytes(oneTensorGGUF(c.GGMLType, c.Elems, raw[:len(raw)-1]))
			if err != nil {
				return // refused at open: as good as refused at read
			}
			if _, _, err := short.Tensor("w"); err == nil {
				t.Fatalf("%s: a data section one byte short was read", c.Type)
			}
		})
	}
}

// requirePlantCaught fails unless got (a dequantization with one planted defect) disagrees with the golden.
func requirePlantCaught(t *testing.T, c dequantGoldenCase, plant string, got []float32) {
	t.Helper()
	if c.firstMismatch(got) < 0 {
		t.Fatalf("%s: plant %q left the golden green", c.Type, plant)
	}
}

// plantTableEntry sets *entry to v for the duration of f. The tables are package state, so a test using
// it must not run in parallel with any other dequant test.
func plantTableEntry[T any](entry *T, v T, f func()) {
	saved := *entry
	*entry = v
	defer func() { *entry = saved }()
	f()
}

// TestNVFP4Dequant_goldenCatchesPlants: one wrong e2m1 entry, ModelOpt's sequential nibble order in place of
// ggml's split order, and a decode that honors the ue4m3 sign bit each turn the NVFP4 golden red.
func TestNVFP4Dequant_goldenCatchesPlants(t *testing.T) {
	c := dequantGoldenCaseOf(t, "NVFP4")

	var got []float32
	plantTableEntry(&mxfp4KValues[7], 11, func() { got = c.dequant(t) })
	requirePlantCaught(t, c, "e2m1 code 7 = 11", got)

	right := c.dequant(t)
	seq := make([]float32, len(right))
	for s := 0; s < len(right); s += 16 {
		for j := range 8 {
			seq[s+2*j] = right[s+j]
			seq[s+2*j+1] = right[s+j+8]
		}
	}
	requirePlantCaught(t, c, "sequential nibble order", seq)

	raw, err := hex.DecodeString(c.RawHex)
	if err != nil {
		t.Fatalf("decode raw_hex: %v", err)
	}
	signed := make([]float32, len(right))
	copy(signed, right)
	for blk := range len(raw) / 36 {
		for s := range 4 {
			if raw[blk*36+s]&0x80 == 0 {
				continue
			}
			for j := range 16 {
				signed[blk*64+16*s+j] = -signed[blk*64+16*s+j]
			}
		}
	}
	requirePlantCaught(t, c, "ue4m3 sign bit honored", signed)
}

// dequantRaw dequantizes raw (the case's bytes, possibly rearranged) as the case's type.
func (c dequantGoldenCase) dequantRaw(raw []byte) []float32 {
	bs, _ := ggmlBlockElems(c.GGMLType)
	got := make([]float32, c.Elems)
	dequantRange(c.GGMLType, raw, 0, got, bs)
	return got
}

func (c dequantGoldenCase) raw(t *testing.T) []byte {
	t.Helper()
	b, err := hex.DecodeString(c.RawHex)
	if err != nil {
		t.Fatalf("decode raw_hex: %v", err)
	}
	return b
}

// otherMagnitude returns a grid magnitude other than g from the same grid.
func otherMagnitude(grid []int8, g int8) int8 {
	for _, v := range grid {
		if v != g {
			return v
		}
	}
	panic("grid holds one value")
}

// TestIQXXSDequant_goldenCatchesPlants: for IQ2_XXS, IQ2_XS and IQ3_XXS, one wrong grid magnitude (an entry
// in the middle of the codebook), one wrong sign-table entry, and a misread field order each turn the
// golden red. A field order is planted by rearranging the raw bytes and decoding them with the real kernel,
// which equals decoding the original bytes in that order.
func TestIQXXSDequant_goldenCatchesPlants(t *testing.T) {
	grids := map[string][]int8{"IQ2_XXS": iq2xxsGrid, "IQ2_XS": iq2xsGrid, "IQ3_XXS": iq3xxsGrid}
	for typ, grid := range grids {
		c := dequantGoldenCaseOf(t, typ)
		e := &grid[len(grid)/2+3]
		var got []float32
		plantTableEntry(e, otherMagnitude(grid, *e), func() { got = c.dequant(t) })
		requirePlantCaught(t, c, "one grid magnitude", got)

		plantTableEntry(&ksignsIQ2XS[77], ksignsIQ2XS[77]^1, func() { got = c.dequant(t) })
		requirePlantCaught(t, c, "one sign-table entry", got)
	}

	// IQ2_XS: the two 4-bit scales of a sub-block read high nibble first.
	c := dequantGoldenCaseOf(t, "IQ2_XS")
	raw := c.raw(t)
	for blk := range len(raw) / 74 {
		for i := 66; i < 74; i++ {
			b := raw[blk*74+i]
			raw[blk*74+i] = b<<4 | b>>4
		}
	}
	requirePlantCaught(t, c, "scale nibbles swapped", c.dequantRaw(raw))

	// IQ2_XXS: the grid word and the sign-and-scale word of a sub-block read in the other order.
	c = dequantGoldenCaseOf(t, "IQ2_XXS")
	raw = c.raw(t)
	for blk := range len(raw) / 66 {
		for ib := range 8 {
			w := raw[blk*66+2+8*ib:][:8]
			var tmp [4]byte
			copy(tmp[:], w[:4])
			copy(w[:4], w[4:])
			copy(w[4:], tmp[:])
		}
	}
	requirePlantCaught(t, c, "grid and sign words swapped", c.dequantRaw(raw))

	// IQ3_XXS: the two grid indices that share a sign byte read in the other order.
	c = dequantGoldenCaseOf(t, "IQ3_XXS")
	raw = c.raw(t)
	for blk := range len(raw) / 98 {
		for k := 0; k < 64; k += 2 {
			q := raw[blk*98+2+k:][:2]
			q[0], q[1] = q[1], q[0]
		}
	}
	requirePlantCaught(t, c, "grid index pair swapped", c.dequantRaw(raw))
}

// permuteBlocks returns a copy of raw with f applied to each blockBytes-sized block in place.
func permuteBlocks(raw []byte, blockBytes int, f func(b []byte)) []byte {
	out := append([]byte(nil), raw...)
	for o := 0; o+blockBytes <= len(out); o += blockBytes {
		f(out[o : o+blockBytes])
	}
	return out
}

// TestLowBitDequant_goldenCatchesPlants covers Q4_1, Q5_1, IQ1_S, IQ1_M, TQ1_0, TQ2_0 and Q2_0: for each, a
// misread field order (planted by rearranging the raw bytes, or the output for TQ1_0's trit order), and for
// the IQ1 types one wrong grid value, turn the golden red. Q2_0 also goes red with its scale read from the
// block's end, TQ2_0's layout.
func TestLowBitDequant_goldenCatchesPlants(t *testing.T) {
	swapNibbles := func(b []byte) {
		for i := range b {
			b[i] = b[i]<<4 | b[i]>>4
		}
	}

	c := dequantGoldenCaseOf(t, "Q4_1")
	requirePlantCaught(t, c, "nibble halves swapped", c.dequantRaw(permuteBlocks(c.raw(t), 20, func(b []byte) { swapNibbles(b[4:]) })))

	c = dequantGoldenCaseOf(t, "Q5_1")
	requirePlantCaught(t, c, "qh halves swapped", c.dequantRaw(permuteBlocks(c.raw(t), 24, func(b []byte) {
		b[4], b[5], b[6], b[7] = b[6], b[7], b[4], b[5]
	})))

	c = dequantGoldenCaseOf(t, "IQ1_S")
	e := &iq1sGrid[len(iq1sGrid)/2+5]
	var got []float32
	plantTableEntry(e, otherMagnitude(iq1sGrid, *e), func() { got = c.dequant(t) })
	requirePlantCaught(t, c, "one grid value", got)
	requirePlantCaught(t, c, "delta sign inverted", c.dequantRaw(permuteBlocks(c.raw(t), 50, func(b []byte) {
		for ib := range 8 {
			b[34+2*ib+1] ^= 0x80
		}
	})))

	c = dequantGoldenCaseOf(t, "IQ1_M")
	requirePlantCaught(t, c, "qh nibbles swapped", c.dequantRaw(permuteBlocks(c.raw(t), 56, func(b []byte) { swapNibbles(b[32:48]) })))

	c = dequantGoldenCaseOf(t, "TQ1_0")
	right := c.dequant(t)
	rev := append([]float32(nil), right...)
	for blk := 0; blk < len(right); blk += 256 {
		for n := range 5 {
			copy(rev[blk+32*n:blk+32*n+32], right[blk+32*(4-n):blk+32*(4-n)+32])
		}
	}
	requirePlantCaught(t, c, "trit order reversed", rev)

	c = dequantGoldenCaseOf(t, "TQ2_0")
	requirePlantCaught(t, c, "2-bit fields reversed", c.dequantRaw(permuteBlocks(c.raw(t), 66, func(b []byte) {
		for i := range 64 {
			x := b[i]
			b[i] = x>>6&3 | (x>>4&3)<<2 | (x>>2&3)<<4 | (x&3)<<6
		}
	})))

	c = dequantGoldenCaseOf(t, "Q2_0")
	requirePlantCaught(t, c, "2-bit fields reversed", c.dequantRaw(permuteBlocks(c.raw(t), 18, func(b []byte) {
		for i := 2; i < 18; i++ {
			x := b[i]
			b[i] = x>>6&3 | (x>>4&3)<<2 | (x>>2&3)<<4 | (x&3)<<6
		}
	})))
	requirePlantCaught(t, c, "scale after the codes", c.dequantRaw(permuteBlocks(c.raw(t), 18, func(b []byte) {
		d0, d1 := b[0], b[1]
		copy(b, b[2:])
		b[16], b[17] = d0, d1
	})))
}
