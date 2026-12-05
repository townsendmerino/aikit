package ann

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// TestHNSW_int8SmallIndexRoundTrip: an int8 index of 1 to 4 vectors survives
// MarshalBinary -> Load. An int8 component is one byte, so with so few vectors
// dim exceeds remaining/4, and dim must not be bounded at four bytes a component.
func TestHNSW_int8SmallIndexRoundTrip(t *testing.T) {
	for _, tc := range []struct{ n, dim int }{
		{1, 384}, {2, 384}, {3, 384}, {1, 768}, {3, 768}, {1, 32}, {4, 384},
	} {
		rng := rand.New(rand.NewPCG(7, uint64(tc.n*1000+tc.dim)))
		vecs := randUnitSet(rng, tc.n, tc.dim)
		h := BuildHNSW(vecs, Config{Seed: 1, Int8: true})
		blob, err := h.MarshalBinary()
		if err != nil {
			t.Fatalf("n=%d dim=%d: MarshalBinary: %v", tc.n, tc.dim, err)
		}
		g, err := Load(blob)
		if err != nil {
			t.Errorf("n=%d dim=%d: Load(MarshalBinary()) failed: %v", tc.n, tc.dim, err)
			continue
		}
		q := vecs[0]
		if want, got := h.Query(q, 3), g.Query(q, 3); !reflect.DeepEqual(want, got) {
			t.Errorf("n=%d dim=%d: query differs after round trip: want %v got %v", tc.n, tc.dim, want, got)
		}
	}
}

// TestHNSW_int8SmallIndexMmapRoundTrip: the same through WriteTo -> LoadHNSWMmap.
func TestHNSW_int8SmallIndexMmapRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	vecs := randUnitSet(rng, 2, 384)
	h := BuildHNSW(vecs, Config{Seed: 1, Int8: true})
	var buf bytes.Buffer
	if _, err := h.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "small.hnsw")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	g, err := LoadHNSWMmap(path)
	if err != nil {
		t.Fatalf("LoadHNSWMmap of a just-written 2-vector int8 index failed: %v", err)
	}
	defer g.Close()
	if want, got := h.Query(vecs[1], 2), g.Query(vecs[1], 2); !reflect.DeepEqual(want, got) {
		t.Errorf("query differs: want %v got %v", want, got)
	}
}

// TestHNSW_largeEfRoundTrip: an index built with an EfSearch above 1<<20 loads
// back with the same value; one above the int32 the format stores is clamped by
// NewHNSW, so it round-trips too.
func TestHNSW_largeEfRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 3))
	vecs := randUnitSet(rng, 50, 16)
	for _, c := range []struct{ ef, want int }{
		{1<<20 + 1, 1<<20 + 1},
		{math.MaxInt, math.MaxInt32},
	} {
		h := BuildHNSW(vecs, Config{Seed: 1, EfSearch: c.ef, EfConstruction: c.ef})
		if got := h.Query(vecs[0], 5); len(got) != 5 {
			t.Fatalf("EfSearch=%d: built index returns %d hits", c.ef, len(got))
		}
		blob, err := h.MarshalBinary()
		if err != nil {
			t.Fatal(err)
		}
		g, err := Load(blob)
		if err != nil {
			t.Errorf("EfSearch=%d: Load(MarshalBinary()) failed: %v", c.ef, err)
			continue
		}
		if g.efSearch != c.want || g.efConstruction != c.want {
			t.Errorf("EfSearch=EfConstruction=%d: loaded as %d, %d; want %d", c.ef, g.efSearch, g.efConstruction, c.want)
		}
		if want, got := h.Query(vecs[3], 5), g.Query(vecs[3], 5); !reflect.DeepEqual(want, got) {
			t.Errorf("EfSearch=%d: query differs after round trip: %v vs %v", c.ef, want, got)
		}
	}
}

// TestLoad_zeroM0ThenAddIsReachable: a blob whose m0 is 0, which NewHNSW never
// writes, must not load into an index whose Add inserts nodes with no layer-0
// edges; either Load rejects it or the added vector is found.
func TestLoad_zeroM0ThenAddIsReachable(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 3))
	h := BuildHNSW(randUnitSet(rng, 50, 16), Config{Seed: 1})
	b, err := h.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	// header: magic, version, flags, dim, ndocs, m, m0, efConstruction, efSearch, entry, maxLayer (u32 each)
	binary.LittleEndian.PutUint32(b[24:], 0) // m0
	g, err := Load(b)
	if err != nil {
		return // rejected: the behaviour this test asks for
	}
	nv := randUnit(rng, 16)
	id := g.Add(nv)
	hits := g.QueryEf(nv, 1, g.Len())
	if len(hits) != 1 || hits[0].Index != id {
		t.Errorf("Load accepted m0=0; vector added as id %d is not found by an exhaustive query for itself: %v", id, hits)
	}
}

// TestClosedMmapIndex_marshalFails: after Close releases the mapping,
// MarshalBinary on either mapped type and HNSW.WriteTo return an error, as
// FlatI8.WriteTo does, rather than a nil error and a truncated blob.
func TestClosedMmapIndex_marshalFails(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(1, 2))
	vecs := randUnitSet(rng, 50, 16)

	fb, _ := NewFlatI8(vecs).MarshalBinary()
	fp := filepath.Join(dir, "f.bin")
	if err := os.WriteFile(fp, fb, 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := LoadFlatI8Mmap(fp)
	if err != nil {
		t.Fatal(err)
	}
	f.Close()
	if out, err := f.MarshalBinary(); err == nil {
		_, lerr := LoadFlatI8(out)
		t.Errorf("FlatI8.MarshalBinary on a closed index: nil error, %d bytes (the open index marshals to %d); LoadFlatI8 of it: %v", len(out), len(fb), lerr)
	}

	hb, _ := BuildHNSW(vecs, Config{Seed: 1}).MarshalBinary()
	hp := filepath.Join(dir, "h.bin")
	if err := os.WriteFile(hp, hb, 0o644); err != nil {
		t.Fatal(err)
	}
	h, err := LoadHNSWMmap(hp)
	if err != nil {
		t.Fatal(err)
	}
	h.Close()
	if out, err := h.MarshalBinary(); err == nil {
		_, lerr := Load(out)
		t.Errorf("HNSW.MarshalBinary on a closed index: nil error, %d bytes (the open index marshals to %d); Load of it: %v", len(out), len(hb), lerr)
	}
	var buf bytes.Buffer
	if n, err := h.WriteTo(&buf); err == nil {
		t.Errorf("HNSW.WriteTo on a closed index: nil error, wrote %d bytes (the open index is %d)", n, len(hb))
	}
}

// TestLoad_graphCountAtUint32Max: a stored list count of 0xFFFFFFFF (or
// 0x80000000) plus one must be bounded as an unsigned value, so the load fails
// with ErrFormat rather than wrapping to a zero or negative length on a 32-bit
// target.
func TestLoad_graphCountAtUint32Max(t *testing.T) {
	const n, dim = 20, 8
	rng := rand.New(rand.NewPCG(4, 4))
	blob, err := BuildHNSW(randUnitSet(rng, n, dim), Config{Seed: 1}).MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	at := hnswHeaderBytes + n*dim*4 + n*4 // listStart[ndocs]: the total list count
	for _, v := range []uint32{math.MaxUint32, 1 << 31} {
		b := bytes.Clone(blob)
		binary.LittleEndian.PutUint32(b[at:], v)
		if _, err := Load(b); !errors.Is(err, ErrFormat) {
			t.Errorf("list count %#x: Load err = %v, want ErrFormat", v, err)
		}
	}
}
