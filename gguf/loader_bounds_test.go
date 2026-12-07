package gguf

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
)

func testGGUFOneTensor(dims []uint64, typ uint32, dataBytes int) []byte {
	var b bytes.Buffer
	le := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("GGUF")
	le(uint32(3))
	le(uint64(1)) // tensor count
	le(uint64(0)) // kv count
	le(uint64(1))
	b.WriteString("w")
	le(uint32(len(dims)))
	for _, d := range dims {
		le(d)
	}
	le(typ)
	le(uint64(0))
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(make([]byte, dataBytes))
	return b.Bytes()
}

func TestDequantMXFP4Blocks_hugeBlockCountErrors(t *testing.T) {
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("DequantMXFP4Blocks(nil, 1<<59, nil) panicked instead of returning an error: %v", r)
		}
	}()
	if err := DequantMXFP4Blocks(nil, 1<<59, nil); err == nil {
		t.Fatal("DequantMXFP4Blocks(nil, 1<<59, nil) returned nil")
	}
}

func TestRowDequantizer_hugeStartErrors(t *testing.T) {
	g, err := OpenGGUFBytes(testGGUFOneTensor([]uint64{4}, ggmlTypeF32, 16))
	if err != nil {
		t.Fatal(err)
	}
	_, into, err := g.RowDequantizer("w")
	if err != nil {
		t.Fatal(err)
	}
	if err := into(5, make([]float32, 1)); err == nil {
		t.Fatal("control: start=5 of 4 should be an error")
	}
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("into(math.MaxInt, dst[1]) panicked instead of returning the range error: %v", r)
		}
	}()
	if err := into(math.MaxInt, make([]float32, 1)); err == nil {
		t.Fatal("into(math.MaxInt, dst[1]) returned nil")
	}
}

func TestGGUFTensorBytes_dimProductOverflowRejected(t *testing.T) {
	g, err := OpenGGUFBytes(testGGUFOneTensor([]uint64{1<<61 + 1, 8}, ggmlTypeF32, 64))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := g.Tensor("w"); err == nil {
		t.Fatal("control: Tensor should reject dims [2^61+1, 8]")
	}
	if n, ok := g.TensorBytes("w"); ok {
		t.Fatalf("TensorBytes reports %d bytes, ok=true for a tensor whose dims [2^61+1, 8] cannot be read", n)
	}
}
