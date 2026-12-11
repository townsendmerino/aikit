package safetensors

import (
	"encoding/binary"
	"fmt"
	"math"
	"testing"
	"testing/fstest"
	"time"
)

func testSafetensorsBlob(header string, payload []byte) []byte {
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	out = append(out, header...)
	return append(out, payload...)
}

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

func TestSafetensorsShards_weightMapDecidesDuplicate(t *testing.T) {
	f32 := func(v float32) []byte { return binary.LittleEndian.AppendUint32(nil, math.Float32bits(v)) }
	hdr := `{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`
	fsys := fstest.MapFS{
		"model.safetensors.index.json": {Data: []byte(`{"weight_map":{"w":"a.safetensors","other":"b.safetensors"}}`)},
		"a.safetensors":                {Data: testSafetensorsBlob(hdr, f32(1))},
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
		t.Fatalf("tensor \"w\" = %v, want 1 (weight_map says it lives in a.safetensors)", w[0])
	}
	fsys["model.safetensors.index.json"] = &fstest.MapFile{Data: []byte(`{"weight_map":{"other":"a.safetensors","w":"b.safetensors"}}`)}
	sf, err = OpenSafetensorsShardedFromFS(fsys, "model.safetensors.index.json")
	if err != nil {
		t.Fatalf("index names \"other\" in a.safetensors, which lacks it, and only b.safetensors holds it: %v", err)
	}
	for name, want := range map[string]float32{"w": 2, "other": 3} { // both from b.safetensors
		got, err := sf.TensorF32(name)
		if err != nil {
			t.Fatal(err)
		}
		if got[0] != want {
			t.Errorf("tensor %q = %v, want %v from b.safetensors", name, got[0], want)
		}
	}
}
