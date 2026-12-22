package linalg

import (
	"encoding/hex"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/ggmltab"
)

// ggmlGoldenCase is one type's case in testdata/iq_dequant_golden.json: raw blocks and gguf-py's dequantization of
// them (scripts/oracle/pin_iq_dequant.py). gguf-py implements ggml's dequantize_row_<type>, so these values are the
// "ggml's dequantization" half of the native kinds' reference.
type ggmlGoldenCase struct {
	Type     string    `json:"type"`
	Elems    int       `json:"elems"`
	RawHex   string    `json:"raw_hex"`
	Expected []float32 `json:"expected"`
	raw      []byte
}

// ggmlGoldenKinds maps the golden's type names to the native kinds.
var ggmlGoldenKinds = map[string]Kind{
	"Q2_0": KindQ2_0, "MXFP4": KindMXFP4, "NVFP4": KindNVFP4,
	"IQ1_S": KindIQ1S, "IQ1_M": KindIQ1M,
	"IQ2_XXS": KindIQ2XXS, "IQ2_XS": KindIQ2XS, "IQ2_S": KindIQ2S,
	"IQ3_XXS": KindIQ3XXS, "IQ3_S": KindIQ3S,
	"IQ4_NL": KindIQ4NL, "IQ4_XS": KindIQ4XS,
}

// ggmlGoldenBPR chooses blocks per row from c so the golden yields at least two rows (for parallel fan-out) while
// reaching K >= 128 whenever the golden has enough blocks.
func ggmlGoldenBPR(f *ggmlFormat, c ggmlGoldenCase) int {
	return min(max(1, 128/f.blockElems), max(1, c.Elems/(2*f.blockElems)))
}

func loadGGMLGolden(t *testing.T) map[Kind]ggmlGoldenCase {
	t.Helper()
	b, err := os.ReadFile("../testdata/iq_dequant_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		Cases []ggmlGoldenCase `json:"cases"`
	}
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}
	out := map[Kind]ggmlGoldenCase{}
	for _, c := range g.Cases {
		k, ok := ggmlGoldenKinds[c.Type]
		if !ok {
			continue
		}
		if c.raw, err = hex.DecodeString(c.RawHex); err != nil {
			t.Fatalf("%s: raw_hex: %v", c.Type, err)
		}
		if len(c.Expected) != c.Elems {
			t.Fatalf("%s: %d values for %d elems", c.Type, len(c.Expected), c.Elems)
		}
		out[k] = c
	}
	if len(out) != len(ggmlFormats) {
		t.Fatalf("golden has %d of the %d native kinds", len(out), len(ggmlFormats))
	}
	return out
}

// ggmlRowMismatch dequantizes every block of c through kind k's Row, one block per row, and returns the first index
// whose bits differ from the golden, or -1.
func ggmlRowMismatch(t *testing.T, k Kind, c ggmlGoldenCase) (int, float32) {
	t.Helper()
	f := ggmlFormatOfKind(k)
	nb := c.Elems / f.blockElems
	w, err := WrapGGML(k, c.raw, nb, f.blockElems, 1)
	if err != nil {
		t.Fatalf("%s: %v", k, err)
	}
	got := make([]float32, f.blockElems)
	for r := range nb {
		w.Row(r, got)
		for j, v := range got {
			if i := r*f.blockElems + j; math.Float32bits(v) != math.Float32bits(c.Expected[i]) {
				return i, v
			}
		}
	}
	return -1, 0
}

// TestGGMLNative_rowMatchesGolden: each native kind's dequantization is bit-identical to gguf-py's (ggml's formula)
// on every golden block, read one block per row so row indexing is exercised too.
func TestGGMLNative_rowMatchesGolden(t *testing.T) {
	for k, c := range loadGGMLGolden(t) {
		if i, v := ggmlRowMismatch(t, k, c); i >= 0 {
			t.Errorf("%s[%d] = %v (%#08x), want %v (%#08x)", k, i, v, math.Float32bits(v), c.Expected[i], math.Float32bits(c.Expected[i]))
		}
	}
}

// refDotLanes8 is the reference's dot written out from its definition, apart from dotLanes8: lane k mod 8, products
// rounded to f32, then ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7)).
func refDotLanes8(w, a []float32) float32 {
	var l [8]float32
	for k := range w {
		p := float32(w[k] * a[k])
		l[k%8] += p
	}
	return ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))
}

// ggmlGoldenMatrix builds an N×K weight of kind k from the golden's blocks, bpr blocks per row, keeping only rows whose
// golden values are below 1e30 in magnitude (MXFP4's large e8m0 scales would overflow the dot). It returns the raw
// rows and their golden dequantization.
func ggmlGoldenMatrix(k Kind, c ggmlGoldenCase, bpr int) (raw []byte, deq []float32, N, K int) {
	f := ggmlFormatOfKind(k)
	K = bpr * f.blockElems
	rb := bpr * f.blockBytes
rows:
	for r := range c.Elems / K {
		vals := c.Expected[r*K : (r+1)*K]
		for _, v := range vals {
			if math.Abs(float64(v)) > 1e30 {
				continue rows
			}
		}
		raw = append(raw, c.raw[r*rb:(r+1)*rb]...)
		deq = append(deq, vals...)
		N++
	}
	return raw, deq, N, K
}

// TestGGMLNative_matmulMatchesReference: MatmulBT and MatmulBTInto, serial and fanned out, at M = 1 and M = 3, with
// and without an output scale, are bit-identical to the reference built from the golden's dequantization and
// refDotLanes8.
func TestGGMLNative_matmulMatchesReference(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 11))
	for k, c := range loadGGMLGolden(t) {
		f := ggmlFormatOfKind(k)
		bpr := ggmlGoldenBPR(f, c)
		raw, deq, N, K := ggmlGoldenMatrix(k, c, bpr)
		if N < 2 {
			t.Fatalf("%s: only %d usable rows", k, N)
		}
		for _, s := range []float32{1, 3.0517578e-4} {
			w, err := WrapGGML(k, raw, N, K, s)
			if err != nil {
				t.Fatalf("%s: %v", k, err)
			}
			for _, M := range []int{1, 3} {
				a := make([]float32, M*K)
				for i := range a {
					a[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.IntN(5)-2)))
				}
				want := make([]float32, M*N)
				for m := range M {
					for n := range N {
						want[m*N+n] = refDotLanes8(deq[n*K:(n+1)*K], a[m*K:(m+1)*K]) * s
					}
				}
				var par Workspace
				par.SetThreshold(0) // always fan out
				par.SetWorkers(4)
				for name, run := range map[string]func(dst []float32){
					"MatmulBT":          func(dst []float32) { w.MatmulBT(a, dst, M) },
					"MatmulBTInto":      func(dst []float32) { var ws Workspace; w.MatmulBTInto(&ws, a, dst, M) },
					"MatmulBTInto(par)": func(dst []float32) { w.MatmulBTInto(&par, a, dst, M) },
				} {
					got := make([]float32, M*N)
					for i := range got {
						got[i] = float32(math.NaN())
					}
					run(got)
					for i := range got {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("%s %s M=%d s=%v: dst[%d] = %v, want %v", k, name, M, s, i, got[i], want[i])
						}
					}
				}
			}
		}
	}
}

// TestGGMLNative_matmulGateSeesDotOrder: on the same inputs, a plain sequential f32 dot disagrees with the kernel on
// some output of every kind, so the bit-identity gate above would catch a kernel that summed in another order.
func TestGGMLNative_matmulGateSeesDotOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 5))
	for k, c := range loadGGMLGolden(t) {
		f := ggmlFormatOfKind(k)
		raw, deq, N, K := ggmlGoldenMatrix(k, c, ggmlGoldenBPR(f, c))
		w, err := WrapGGML(k, raw, N, K, 1)
		if err != nil {
			t.Fatalf("%s: %v", k, err)
		}
		a := make([]float32, K)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		got := make([]float32, N)
		w.MatmulBT(a, got, 1)
		differs := false
		for n := range N {
			var seq float32
			for i, v := range deq[n*K : (n+1)*K] {
				seq += float32(v * a[i])
			}
			differs = differs || math.Float32bits(seq) != math.Float32bits(got[n])
		}
		if !differs {
			t.Errorf("%s: a sequential dot matched the kernel on all %d rows; the gate cannot see the summation order", k, N)
		}
	}
}

// plantGGML runs f with one defect planted, then restores the state.
func plantGGML(plant, restore func(), f func()) {
	plant()
	defer restore()
	f()
}

// TestGGMLNative_goldenCatchesPlants breaks one table per family (Q2_0's levels, the shared e2m1 table, each IQ grid
// and the sign table) and requires the row gate to go red on every kind that reads it. Not parallel: the tables are
// package state.
func TestGGMLNative_goldenCatchesPlants(t *testing.T) {
	golden := loadGGMLGolden(t)
	bumpGrid := func(g []int8) (func(), func()) {
		saved := append([]int8(nil), g...)
		return func() {
				for i := range g {
					g[i] ^= 1
				}
			}, func() {
				copy(g, saved)
			}
	}
	type plantCase struct {
		name    string
		plant   func()
		restore func()
		kinds   []Kind
	}
	var cases []plantCase
	q2 := q2_0Values
	cases = append(cases, plantCase{"Q2_0 level of code 3 = 3", func() { q2_0Values[3] = 3 }, func() { q2_0Values = q2 }, []Kind{KindQ2_0}})
	e2 := ggmltab.E2M1Doubled
	cases = append(cases, plantCase{"e2m1 code 7 = 11", func() { ggmltab.E2M1Doubled[7] = 11 }, func() { ggmltab.E2M1Doubled = e2 }, []Kind{KindMXFP4, KindNVFP4}})
	iq4 := ggmltab.KValuesIQ4NL
	cases = append(cases, plantCase{"iq4nl code 15 = 112", func() { ggmltab.KValuesIQ4NL[15] = 112 }, func() { ggmltab.KValuesIQ4NL = iq4 }, []Kind{KindIQ4NL, KindIQ4XS}})
	for _, g := range []struct {
		name  string
		grid  []int8
		kinds []Kind
	}{
		{"IQ1SGrid", ggmltab.IQ1SGrid, []Kind{KindIQ1S, KindIQ1M}},
		{"IQ2XXSGrid", ggmltab.IQ2XXSGrid, []Kind{KindIQ2XXS}},
		{"IQ2XSGrid", ggmltab.IQ2XSGrid, []Kind{KindIQ2XS}},
		{"IQ2SGrid", ggmltab.IQ2SGrid, []Kind{KindIQ2S}},
		{"IQ3XXSGrid", ggmltab.IQ3XXSGrid, []Kind{KindIQ3XXS}},
		{"IQ3SGrid", ggmltab.IQ3SGrid, []Kind{KindIQ3S}},
	} {
		p, r := bumpGrid(g.grid)
		cases = append(cases, plantCase{g.name + " low bit flipped", p, r, g.kinds})
	}
	ks := append([]byte(nil), ggmltab.KSignsIQ2XS...)
	cases = append(cases, plantCase{"ksigns bit 0 flipped", func() {
		for i := range ggmltab.KSignsIQ2XS {
			ggmltab.KSignsIQ2XS[i] ^= 1
		}
	}, func() { copy(ggmltab.KSignsIQ2XS, ks) }, []Kind{KindIQ2XXS, KindIQ2XS, KindIQ3XXS}})

	for _, pc := range cases {
		for _, k := range pc.kinds {
			var i int
			plantGGML(pc.plant, pc.restore, func() { i, _ = ggmlRowMismatch(t, k, golden[k]) })
			if i < 0 {
				t.Errorf("%s: plant %q left the golden green", k, pc.name)
			}
		}
	}
	// Restored: every kind is green again.
	for k, c := range golden {
		if i, _ := ggmlRowMismatch(t, k, c); i >= 0 {
			t.Fatalf("%s: red after the plants were restored (index %d)", k, i)
		}
	}
}

// TestGGMLNative_wrap checks WrapGGML's refusals, Kind, the GGML accessor, and that a native weight's Row carries its
// output scale.
func TestGGMLNative_wrap(t *testing.T) {
	golden := loadGGMLGolden(t)
	c := golden[KindIQ2S]
	raw := c.raw[:82]
	for name, err := range map[string]error{
		"unknown kind": func() error { _, err := WrapGGML(KindQ4K, raw, 1, 256, 1); return err }(),
		"short raw":    func() error { _, err := WrapGGML(KindIQ2S, raw[:81], 1, 256, 1); return err }(),
		"ragged cols":  func() error { _, err := WrapGGML(KindIQ2S, raw, 1, 128, 1); return err }(),
		"zero rows":    func() error { _, err := WrapGGML(KindIQ2S, raw, 0, 256, 1); return err }(),
		"zero scale":   func() error { _, err := WrapGGML(KindIQ2S, raw, 1, 256, 0); return err }(),
		"NaN scale":    func() error { _, err := WrapGGML(KindIQ2S, raw, 1, 256, float32(math.NaN())); return err }(),
	} {
		if err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	const s = 0.25
	w, err := WrapGGML(KindIQ2S, raw, 1, 256, s)
	if err != nil {
		t.Fatal(err)
	}
	if w.Kind() != KindIQ2S {
		t.Errorf("Kind = %q", w.Kind())
	}
	if k, r, gs, ok := w.GGML(); !ok || k != KindIQ2S || &r[0] != &raw[0] || gs != s {
		t.Errorf("GGML() = %q, aliased %v, %v, %v", k, ok && &r[0] == &raw[0], gs, ok)
	}
	if _, ok := w.Q4K(); ok {
		t.Error("a native IQ2_S weight answered Q4K")
	}
	q4, err := WrapQ4K(make([]byte, Q4KRowBytes(256)), 1, 256)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, _, ok := q4.GGML(); ok {
		t.Error("a Q4_K weight answered GGML")
	}
	row := make([]float32, 256)
	w.Row(0, row)
	for j, v := range row {
		if want := c.Expected[j] * s; v != want {
			t.Fatalf("Row[%d] = %v, want %v", j, v, want)
		}
	}
	for _, k := range []Kind{
		KindQ2_0, KindMXFP4, KindNVFP4,
		KindIQ1S, KindIQ1M,
		KindIQ2XXS, KindIQ2XS, KindIQ2S,
		KindIQ3XXS, KindIQ3S,
		KindIQ4NL, KindIQ4XS,
	} {
		if !IsGGMLKind(k) {
			t.Errorf("IsGGMLKind(%q) = false", k)
		}
		f := ggmlFormatOfKind(k)
		if rb, ok := GGMLRowBytes(k, f.blockElems); !ok || rb != f.blockBytes {
			t.Errorf("GGMLRowBytes(%q, %d) = %d, %v; want %d, true", k, f.blockElems, rb, ok, f.blockBytes)
		}
	}
	if IsGGMLKind(KindQ4K) || IsGGMLKind(KindInt4) {
		t.Error("IsGGMLKind true for a non-native kind")
	}
}

// matmulGGMLScalarRef is the pure-scalar reference for matmulGGML (dequantGGMLRow + dotLanes8Scalar).
func matmulGGMLScalarRef(f *ggmlFormat, a []float32, raw []byte, dst []float32, M, K, N int, s float32) {
	rb := K / f.blockElems * f.blockBytes
	deq := make([]float32, K)
	for n := range N {
		dequantGGMLRow(f, raw[n*rb:(n+1)*rb], K, deq)
		for m := range M {
			dst[m*N+n] = dotLanes8Scalar(deq, a[m*K:m*K+K]) * s
		}
	}
}

// randomGGMLBlocks builds nblk random valid blocks of format f whose dequantized values are finite and bounded
// (avoiding NaN/Inf from random f16 exponent 31 or extreme e8m0 scales).
func randomGGMLBlocks(f *ggmlFormat, nblk int, rng *rand.Rand) []byte {
	raw := make([]byte, nblk*f.blockBytes)
	for i := range raw {
		raw[i] = byte(rng.Uint32())
	}
	for b := range nblk {
		blk := raw[b*f.blockBytes : (b+1)*f.blockBytes]
		switch f.kind {
		case KindMXFP4:
			// Keep e8m0 in [112, 136] so scales are well-conditioned (2^-16..2^8) and finite.
			blk[0] = byte(112 + rng.IntN(25))
		case KindNVFP4:
			// All 256 ue4m3 values are finite; leave random bytes untouched (includes 0x00 and 0x7F zeros).
		case KindIQ1M:
			// f16 scale split across the top nibbles of the four u16 scales at blk[48:56].
			sign := uint16(rng.IntN(2)) << 15
			exp := uint16(rng.IntN(23)) << 10
			man := uint16(rng.IntN(1024))
			u := sign | exp | man
			blk[49] = (blk[49] & 0x0F) | byte((u&0x000F)<<4)
			blk[51] = (blk[51] & 0x0F) | byte(u&0x00F0)
			blk[53] = (blk[53] & 0x0F) | byte((u>>4)&0x00F0)
			blk[55] = (blk[55] & 0x0F) | byte((u>>8)&0x00F0)
		default:
			// f16 scale at blk[0:2]: choose finite exponents 0..22 (includes subnormals & ±0) and random sign.
			sign := uint16(rng.IntN(2)) << 15
			exp := uint16(rng.IntN(23)) << 10
			man := uint16(rng.IntN(1024))
			u := sign | exp | man
			blk[0] = byte(u)
			blk[1] = byte(u >> 8)
		}
	}
	return raw
}

// TestGGMLNative_dotLanes8BitIdentical verifies dotLanes8 against dotLanes8Scalar over odd and even multiples of 8,
// including Inkling 2's expert widths (1152, 2304).
func TestGGMLNative_dotLanes8BitIdentical(t *testing.T) {
	rng := rand.New(rand.NewPCG(101, 202))
	for _, n := range []int{8, 16, 24, 32, 40, 64, 128, 256, 1152, 2304} {
		w := make([]float32, n)
		a := make([]float32, n)
		for i := range n {
			w[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.IntN(5)-2)))
			a[i] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.IntN(5)-2)))
		}
		got := dotLanes8(w, a)
		want := dotLanes8Scalar(w, a)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("n=%d: dotLanes8 = %v (%#08x), scalar = %v (%#08x)", n, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
}

// TestGGMLNative_simdBitIdenticalRandom verifies every native kind's MatmulBTInto against the pure-scalar reference
// across odd/even block counts, odd/even N, M = 1 and M > 1, serial and parallel fan-out, and outScale != 1.
func TestGGMLNative_simdBitIdenticalRandom(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 99))
	for i := range ggmlFormats {
		f := &ggmlFormats[i]
		// Odd and even block counts, plus Inkling 2's K=1152 (down) or K=2304 (gate/up) when divisible.
		bprs := []int{1, 2, 3, 5}
		if 1152%f.blockElems == 0 {
			bprs = append(bprs, 1152/f.blockElems)
		}
		if 2304%f.blockElems == 0 {
			bprs = append(bprs, 2304/f.blockElems)
		}
		for _, bpr := range bprs {
			K := bpr * f.blockElems
			for _, N := range []int{1, 3, 7, 17} {
				raw := randomGGMLBlocks(f, N*bpr, rng)
				for _, s := range []float32{1, 3.0517578e-4, -0.125} {
					w, err := WrapGGML(f.kind, raw, N, K, s)
					if err != nil {
						t.Fatalf("%s N=%d K=%d: %v", f.kind, N, K, err)
					}
					for _, M := range []int{1, 2, 5} {
						a := make([]float32, M*K)
						for j := range a {
							a[j] = float32(rng.NormFloat64() * math.Pow(10, float64(rng.IntN(5)-2)))
						}
						want := make([]float32, M*N)
						matmulGGMLScalarRef(f, a, raw, want, M, K, N, s)

						var ser, par Workspace
						ser.SetThreshold(1 << 60)
						par.SetThreshold(0)
						par.SetWorkers(4)
						for _, mode := range []struct {
							name string
							ws   *Workspace
						}{{"serial", &ser}, {"parallel", &par}} {
							got := make([]float32, M*N)
							w.MatmulBTInto(mode.ws, a, got, M)
							for j := range got {
								if math.Float32bits(got[j]) != math.Float32bits(want[j]) {
									t.Fatalf("%s %s N=%d K=%d M=%d s=%v dst[%d] = %v (%#08x), want %v (%#08x)",
										f.kind, mode.name, N, K, M, s, j, got[j], math.Float32bits(got[j]), want[j], math.Float32bits(want[j]))
								}
							}
						}
					}
				}
			}
		}
	}
}

// TestGGMLNative_zeroAllocs verifies zero heap allocations per call for every native kind on the M=1 fused path
// and for dotLanes8.
func TestGGMLNative_zeroAllocs(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 17))
	var ws Workspace
	ws.SetThreshold(1 << 60) // serial: no goroutine closure
	for i := range ggmlFormats {
		f := &ggmlFormats[i]
		K := 2 * f.blockElems
		N := 4
		raw := randomGGMLBlocks(f, N*2, rng)
		w, err := WrapGGML(f.kind, raw, N, K, 0.5)
		if err != nil {
			t.Fatalf("%s: %v", f.kind, err)
		}
		a := make([]float32, K)
		dst := make([]float32, N)
		for j := range a {
			a[j] = float32(rng.NormFloat64())
		}
		w.MatmulBTInto(&ws, a, dst, 1) // warm workspace
		allocs := testing.AllocsPerRun(50, func() {
			w.MatmulBTInto(&ws, a, dst, 1)
		})
		if allocs != 0 {
			t.Errorf("%s M=1 serial: %.1f allocs/run, want 0", f.kind, allocs)
		}
	}
	wvec := make([]float32, 256)
	avec := make([]float32, 256)
	allocs := testing.AllocsPerRun(50, func() {
		_ = dotLanes8(wvec, avec)
	})
	if allocs != 0 {
		t.Errorf("dotLanes8: %.1f allocs/run, want 0", allocs)
	}
}

// TestGGMLNative_simdCatchesPlants plants a defect in every lookup table read by the M=1 fused matmul path
// and requires MatmulBT to disagree with the clean golden reference on every kind that reads that table.
func TestGGMLNative_simdCatchesPlants(t *testing.T) {
	golden := loadGGMLGolden(t)
	rng := rand.New(rand.NewPCG(55, 77))
	type fixture struct {
		w    WeightMat
		a    []float32
		want []float32
	}
	fixtures := map[Kind]fixture{}
	for k, c := range golden {
		f := ggmlFormatOfKind(k)
		raw, deq, N, K := ggmlGoldenMatrix(k, c, ggmlGoldenBPR(f, c))
		w, err := WrapGGML(k, raw, N, K, 1)
		if err != nil {
			t.Fatalf("%s: %v", k, err)
		}
		a := make([]float32, K)
		for j := range a {
			a[j] = float32(rng.NormFloat64())
		}
		want := make([]float32, N)
		for n := range N {
			want[n] = refDotLanes8(deq[n*K:(n+1)*K], a)
		}
		fixtures[k] = fixture{w: w, a: a, want: want}
	}

	differs := func(k Kind) bool {
		fx := fixtures[k]
		got := make([]float32, len(fx.want))
		fx.w.MatmulBT(fx.a, got, 1)
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(fx.want[i]) {
				return true
			}
		}
		return false
	}

	bumpGrid := func(g []int8) (func(), func()) {
		saved := append([]int8(nil), g...)
		return func() {
				for i := range g {
					g[i] ^= 1
				}
			}, func() {
				copy(g, saved)
			}
	}
	type plantCase struct {
		name    string
		plant   func()
		restore func()
		kinds   []Kind
	}
	var cases []plantCase
	q2 := q2_0Values
	cases = append(cases, plantCase{"q2_0Values[3]=3", func() { q2_0Values[3] = 3 }, func() { q2_0Values = q2 }, []Kind{KindQ2_0}})
	e2 := ggmltab.E2M1Doubled
	cases = append(cases, plantCase{"E2M1Doubled[7]=11", func() { ggmltab.E2M1Doubled[7] = 11 }, func() { ggmltab.E2M1Doubled = e2 }, []Kind{KindMXFP4, KindNVFP4}})
	iq4 := ggmltab.KValuesIQ4NL
	cases = append(cases, plantCase{"KValuesIQ4NL[15]=112", func() { ggmltab.KValuesIQ4NL[15] = 112 }, func() { ggmltab.KValuesIQ4NL = iq4 }, []Kind{KindIQ4NL, KindIQ4XS}})
	ue := ggmltab.UE4M3HalfTab
	cases = append(cases, plantCase{"UE4M3HalfTab scaled", func() {
		for i := range ggmltab.UE4M3HalfTab {
			ggmltab.UE4M3HalfTab[i] *= 2
		}
	}, func() { ggmltab.UE4M3HalfTab = ue }, []Kind{KindNVFP4}})
	e8 := ggmltab.E8M0HalfTab
	cases = append(cases, plantCase{"E8M0HalfTab scaled", func() {
		for i := range ggmltab.E8M0HalfTab {
			ggmltab.E8M0HalfTab[i] *= 2
		}
	}, func() { ggmltab.E8M0HalfTab = e8 }, []Kind{KindMXFP4}})
	for _, g := range []struct {
		name  string
		grid  []int8
		kinds []Kind
	}{
		{"IQ1SGrid", ggmltab.IQ1SGrid, []Kind{KindIQ1S, KindIQ1M}},
		{"IQ2XXSGrid", ggmltab.IQ2XXSGrid, []Kind{KindIQ2XXS}},
		{"IQ2XSGrid", ggmltab.IQ2XSGrid, []Kind{KindIQ2XS}},
		{"IQ2SGrid", ggmltab.IQ2SGrid, []Kind{KindIQ2S}},
		{"IQ3XXSGrid", ggmltab.IQ3XXSGrid, []Kind{KindIQ3XXS}},
		{"IQ3SGrid", ggmltab.IQ3SGrid, []Kind{KindIQ3S}},
	} {
		p, r := bumpGrid(g.grid)
		cases = append(cases, plantCase{g.name + " flipped", p, r, g.kinds})
	}
	ks := append([]byte(nil), ggmltab.KSignsIQ2XS...)
	cases = append(cases, plantCase{"KSignsIQ2XS flipped", func() {
		for i := range ggmltab.KSignsIQ2XS {
			ggmltab.KSignsIQ2XS[i] ^= 1
		}
	}, func() { copy(ggmltab.KSignsIQ2XS, ks) }, []Kind{KindIQ2XXS, KindIQ2XS, KindIQ3XXS}})

	for _, pc := range cases {
		for _, k := range pc.kinds {
			var caught bool
			plantGGML(pc.plant, pc.restore, func() { caught = differs(k) })
			if !caught {
				t.Errorf("%s: plant %q left M=1 MatmulBT green", k, pc.name)
			}
		}
	}
	for k := range fixtures {
		if differs(k) {
			t.Fatalf("%s: red after plants were restored", k)
		}
	}
}
