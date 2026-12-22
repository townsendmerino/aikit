package gguf

import (
	"bytes"
	"encoding/hex"
	"testing"
)

// TestLowBitRaw_returnsTheBlocks: for every low-bit golden case read as a GGUF tensor, LowBitRaw returns the bytes it
// was given, the case's ggml type name and its dims; a tensor of another type, and a missing one, are ok=false with no
// error.
func TestLowBitRaw_returnsTheBlocks(t *testing.T) {
	want := map[string]bool{
		"Q2_0": true, "MXFP4": true, "NVFP4": true,
		"IQ1_S": true, "IQ1_M": true,
		"IQ2_XXS": true, "IQ2_XS": true, "IQ2_S": true,
		"IQ3_XXS": true, "IQ3_S": true,
		"IQ4_NL": true, "IQ4_XS": true,
	}
	seen := map[string]bool{}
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
		if !want[c.Type] {
			if ok {
				t.Errorf("%s: LowBitRaw answered for a type it does not cover", c.Type)
			}
			continue
		}
		seen[typ] = true
		if !ok || typ != c.Type || !bytes.Equal(got, raw) || len(dims) != 1 || dims[0] != c.Elems {
			t.Errorf("%s: LowBitRaw = dims %v, %q, equal bytes %v, ok %v", c.Type, dims, typ, bytes.Equal(got, raw), ok)
		}
		if _, _, _, ok, err := g.LowBitRaw("missing"); ok || err != nil {
			t.Errorf("%s: a missing tensor answered ok=%v err=%v", c.Type, ok, err)
		}
	}
	for typ := range want {
		if !seen[typ] {
			t.Errorf("golden did not cover low-bit type %s", typ)
		}
	}
	if len(seen) != len(lowBitTypes) {
		t.Fatalf("golden covered %d of the %d low-bit types", len(seen), len(lowBitTypes))
	}
}
