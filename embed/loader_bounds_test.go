package embed

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"testing"
	"testing/fstest"
	"time"
)

// Bounds checks in the loaders' argument and shape validation: an out-of-range request near math.MaxInt must be an
// error, not a wrapped sum that panics or a loop that never ends.

// testSafetensorsBlob wraps a header and payload as a safetensors blob.
func testSafetensorsBlob(header string, payload []byte) []byte {
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	out = append(out, header...)
	return append(out, payload...)
}

// testGGUFOneTensor is a minimal v3 GGUF with one tensor of the given dims/type at offset 0 and a data
// section of dataBytes zero bytes.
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

// TestDequantMXFP4Blocks_hugeBlockCountErrors: nBlocks = 1<<59 would wrap nBlocks*32 to 0 and nBlocks*17 negative,
// so a product-based size check would pass on empty buffers.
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

// TestRowDequantizer_hugeStartErrors: a start near MaxInt would wrap start+len(dst); it must be the same range
// error a smaller out-of-range start gets.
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

// TestSubF32_hugeStartErrors: the same for Tensor.SubF32's start+count.
func TestSubF32_hugeStartErrors(t *testing.T) {
	sf, err := parseSafetensors(testSafetensorsBlob(`{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}`, make([]byte, 16)))
	if err != nil {
		t.Fatal(err)
	}
	tn, err := sf.Tensor("w")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tn.SubF32(5, 1); err == nil {
		t.Fatal("control: SubF32(5,1) of 4 should be an error")
	}
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("SubF32(math.MaxInt, 1) panicked instead of returning the bounds error: %v", r)
		}
	}()
	if _, err := tn.SubF32(math.MaxInt, 1); err == nil {
		t.Fatal("SubF32(math.MaxInt, 1) returned nil")
	}
}

// TestSubF32Transposed_zeroColsReturns: with cols == 0 the request is empty and in bounds for any rows, so it must
// return at once; a tile loop over rows = MaxInt would never end (r0 wraps negative).
func TestSubF32Transposed_zeroColsReturns(t *testing.T) {
	sf, err := parseSafetensors(testSafetensorsBlob(`{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}`, make([]byte, 16)))
	if err != nil {
		t.Fatal(err)
	}
	tn, err := sf.Tensor("w")
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan string, 1)
	go func() {
		out, err := tn.SubF32Transposed(0, math.MaxInt, 0)
		done <- fmt.Sprintf("len=%d err=%v", len(out), err)
	}()
	select {
	case res := <-done:
		if res != "len=0 err=<nil>" {
			t.Fatalf("SubF32Transposed(0, math.MaxInt, 0): %s, want an empty result and no error", res)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("SubF32Transposed(0, math.MaxInt, 0) did not return within 3s (an empty, in-bounds request)")
	}
}

// TestGGUFTensorBytes_dimProductOverflowRejected: dims [2^61+1, 8] wrap to 8 elements in an unchecked product.
// TensorBytes must reject the tensor as Tensor and RowDequantizer do, not size it at 32 bytes.
func TestGGUFTensorBytes_dimProductOverflowRejected(t *testing.T) {
	g, err := OpenGGUFBytes(testGGUFOneTensor([]uint64{1<<61 + 1, 8}, ggmlTypeF32, 64))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := g.Tensor("w"); err == nil {
		t.Fatal("control: Tensor should reject dims [2^61+1, 8]")
	}
	if n, ok := g.TensorBytes("w"); ok {
		t.Fatalf("TensorBytes reports %d bytes, ok=true for a tensor whose dims [2^61+1, 8] cannot be read (product wrapped to 8 elements)", n)
	}
}

// TestSafetensors_zeroDimAnyPosition: a zero-element tensor loads whether the zero dim comes first or last, even when
// the other dim exceeds the payload size: [0, 8] and [8, 0] describe the same empty byte range.
func TestSafetensors_zeroDimAnyPosition(t *testing.T) {
	payload := make([]byte, 4)
	if _, err := parseSafetensors(testSafetensorsBlob(
		`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"e":{"dtype":"F32","shape":[0,8],"data_offsets":[4,4]}}`, payload)); err != nil {
		t.Fatalf("control: shape [0,8] should load: %v", err)
	}
	if _, err := parseSafetensors(testSafetensorsBlob(
		`{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"e":{"dtype":"F32","shape":[8,0],"data_offsets":[4,4]}}`, payload)); err != nil {
		t.Fatalf("shape [8,0] (zero elements, empty byte range) rejected: %v", err)
	}
}

// TestSafetensorsShards_weightMapDecidesDuplicate: when two shards carry the same tensor name, the copy served is the
// one in the shard the index's weight_map names, not whichever file sorts last.
func TestSafetensorsShards_weightMapDecidesDuplicate(t *testing.T) {
	f32 := func(v float32) []byte { return binary.LittleEndian.AppendUint32(nil, math.Float32bits(v)) }
	hdr := `{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	fsys := fstest.MapFS{
		"model.safetensors.index.json": {Data: []byte(`{"weight_map":{"w":"a.safetensors","other":"b.safetensors"}}`)},
		"a.safetensors":                {Data: testSafetensorsBlob(hdr, f32(1))}, // the shard weight_map names for "w"
		"b.safetensors": {Data: testSafetensorsBlob(
			`{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"other":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`,
			append(f32(2), f32(3)...))},
	}
	sf, err := OpenSafetensorsShardedFromFS(fsys, "model.safetensors.index.json")
	if err != nil {
		t.Fatal(err)
	}
	w, err := sf.TensorF32("w")
	if err != nil {
		t.Fatal(err)
	}
	if w[0] != 1 {
		t.Fatalf("tensor \"w\" = %v, want 1 (weight_map says it lives in a.safetensors); got the copy in b.safetensors", w[0])
	}
	// The weight_map naming a shard that lacks the tensor is an error, even when another shard has it.
	fsys["model.safetensors.index.json"] = &fstest.MapFile{Data: []byte(`{"weight_map":{"other":"a.safetensors","w":"b.safetensors"}}`)}
	if _, err := OpenSafetensorsShardedFromFS(fsys, "model.safetensors.index.json"); err == nil {
		t.Fatal("index names \"other\" in a.safetensors, which lacks it: want an error")
	}
}
