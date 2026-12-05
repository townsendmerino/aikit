package embed

import (
	"bytes"
	"encoding/hex"
	"testing"
)

// TestLowBitRaw_returnsTheBlocks: for every low-bit golden case read as a GGUF tensor, LowBitRaw returns the bytes it
// was given, the case's ggml type name and its dims; a tensor of another type, and a missing one, are ok=false with no
// error.
func TestLowBitRaw_returnsTheBlocks(t *testing.T) {
	seen := 0
	for _, c := range loadDequantGolden(t) {
		raw, err := hex.DecodeString(c.RawHex)
		if err != nil {
			t.Fatalf("decode raw_hex: %v", err)
		}
		g, err := OpenGGUFBytes(oneTensorGGUF(c.GGMLType, c.Elems, raw))
		if err != nil {
			t.Fatalf("%s: open: %v", c.Type, err)
		}
		dims, typ, got, ok, err := g.LowBitRaw("w")
		if err != nil {
			t.Fatalf("%s: %v", c.Type, err)
		}
		if _, low := lowBitTypes[c.GGMLType]; !low {
			if ok {
				t.Errorf("%s: LowBitRaw answered for a type it does not cover", c.Type)
			}
			continue
		}
		seen++
		if !ok || typ != c.Type || !bytes.Equal(got, raw) || len(dims) != 1 || dims[0] != c.Elems {
			t.Errorf("%s: LowBitRaw = dims %v, %q, equal bytes %v, ok %v", c.Type, dims, typ, bytes.Equal(got, raw), ok)
		}
		if _, _, _, ok, err := g.LowBitRaw("missing"); ok || err != nil {
			t.Errorf("%s: a missing tensor answered ok=%v err=%v", c.Type, ok, err)
		}
	}
	if seen != len(lowBitTypes) {
		t.Fatalf("golden covered %d of the %d low-bit types", seen, len(lowBitTypes))
	}
}
