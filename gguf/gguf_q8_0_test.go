package gguf

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"unsafe"
)

func buildQ8_0TestGGUF(t *testing.T, q8Raw []byte, dims []uint64) string {
	t.Helper()
	var buf []byte
	putU32 := func(v uint32) { buf = binary.LittleEndian.AppendUint32(buf, v) }
	putU64 := func(v uint64) { buf = binary.LittleEndian.AppendUint64(buf, v) }
	putStr := func(s string) {
		putU64(uint64(len(s)))
		buf = append(buf, s...)
	}

	// Header: magic, version=3, nTensors=2 (one Q8_0, one F32), nKV=0.
	buf = append(buf, "GGUF"...)
	putU32(3)
	putU64(2)
	putU64(0)

	// Tensor 0: "w.q8_0", type Q8_0, offset 0.
	putStr("w.q8_0")
	putU32(uint32(len(dims)))
	for _, d := range dims {
		putU64(d)
	}
	putU32(ggmlTypeQ8_0)
	putU64(0)

	// Tensor 1: "w.f32", 4 elements, type F32, aligned after q8Raw.
	f32Off := uint64((len(q8Raw) + 31) &^ 31)
	putStr("w.f32")
	putU32(1)
	putU64(4)
	putU32(ggmlTypeF32)
	putU64(f32Off)

	// Pad header to default 32-byte alignment.
	for len(buf)%32 != 0 {
		buf = append(buf, 0)
	}
	dataStart := len(buf)
	buf = append(buf, q8Raw...)
	for len(buf)-dataStart < int(f32Off) {
		buf = append(buf, 0)
	}
	for i := range 4 {
		buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(float32(i+1)))
	}

	p := filepath.Join(t.TempDir(), "q8_0.gguf")
	if err := os.WriteFile(p, buf, 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestQ8_0Raw_contractAndGolden(t *testing.T) {
	b, err := os.ReadFile(filepath.Join("..", "testdata", "q8_0_dequant_golden.json"))
	if err != nil {
		t.Fatal(err)
	}
	var gdoc struct {
		Blocks  int      `json:"blocks"`
		RawHex  string   `json:"raw_hex"`
		F32Bits []uint32 `json:"f32_bits"`
	}
	if err := json.Unmarshal(b, &gdoc); err != nil {
		t.Fatal(err)
	}
	q8Raw, err := hex.DecodeString(gdoc.RawHex)
	if err != nil {
		t.Fatal(err)
	}
	// 6 blocks = 192 elements arranged as 2 rows × 96 cols (multiple of 32, NOT 256).
	path := buildQ8_0TestGGUF(t, q8Raw, []uint64{96, 2})
	g, err := OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()

	dims, raw, ok, err := g.Q8_0Raw("w.q8_0")
	if err != nil || !ok {
		t.Fatalf("Q8_0Raw(w.q8_0): ok=%v err=%v", ok, err)
	}
	if len(dims) != 2 || dims[0] != 96 || dims[1] != 2 {
		t.Fatalf("dims = %v, want [96 2]", dims)
	}
	if len(raw) != len(q8Raw) {
		t.Fatalf("len(raw) = %d, want %d", len(raw), len(q8Raw))
	}
	// Alias check: raw points inside g.data (the read-only mmap).
	base := uintptr(unsafe.Pointer(&g.data[0]))
	end := base + uintptr(len(g.data))
	ptr := uintptr(unsafe.Pointer(&raw[0]))
	if ptr < base || ptr+uintptr(len(raw)) > end {
		t.Fatalf("Q8_0Raw returned a copy (%#x outside [%#x, %#x))", ptr, base, end)
	}

	// RowDequantizer matches the gguf-py golden bit-for-bit.
	_, into, err := g.RowDequantizer("w.q8_0")
	if err != nil {
		t.Fatal(err)
	}
	got := make([]float32, 192)
	if err := into(0, got[:96]); err != nil {
		t.Fatal(err)
	}
	if err := into(96, got[96:]); err != nil {
		t.Fatal(err)
	}
	for i, want := range gdoc.F32Bits {
		if gb := math.Float32bits(got[i]); gb != want {
			t.Fatalf("dequant[%d] = %#08x, want %#08x", i, gb, want)
		}
	}

	// Non-Q8_0 tensor and missing tensor: ok=false, err=nil.
	if _, _, ok, err := g.Q8_0Raw("w.f32"); err != nil || ok {
		t.Fatalf("Q8_0Raw(w.f32): ok=%v err=%v, want false, nil", ok, err)
	}
	if _, _, ok, err := g.Q8_0Raw("missing"); err != nil || ok {
		t.Fatalf("Q8_0Raw(missing): ok=%v err=%v, want false, nil", ok, err)
	}
}
