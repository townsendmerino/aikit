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
	"IQ1_S": KindIQ1S, "IQ2_XXS": KindIQ2XXS, "IQ2_XS": KindIQ2XS, "IQ2_S": KindIQ2S,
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
		bpr := max(1, 128/f.blockElems)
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
		raw, deq, N, K := ggmlGoldenMatrix(k, c, max(1, 128/f.blockElems))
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
	for _, g := range []struct {
		name string
		grid []int8
		kind Kind
	}{
		{"IQ1SGrid", ggmltab.IQ1SGrid, KindIQ1S},
		{"IQ2XXSGrid", ggmltab.IQ2XXSGrid, KindIQ2XXS},
		{"IQ2XSGrid", ggmltab.IQ2XSGrid, KindIQ2XS},
		{"IQ2SGrid", ggmltab.IQ2SGrid, KindIQ2S},
	} {
		p, r := bumpGrid(g.grid)
		cases = append(cases, plantCase{g.name + " low bit flipped", p, r, []Kind{g.kind}})
	}
	ks := append([]byte(nil), ggmltab.KSignsIQ2XS...)
	cases = append(cases, plantCase{"ksigns bit 0 flipped", func() {
		for i := range ggmltab.KSignsIQ2XS {
			ggmltab.KSignsIQ2XS[i] ^= 1
		}
	}, func() { copy(ggmltab.KSignsIQ2XS, ks) }, []Kind{KindIQ2XXS, KindIQ2XS}})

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
	for _, k := range []Kind{KindQ2_0, KindMXFP4, KindNVFP4, KindIQ1S, KindIQ2XXS, KindIQ2XS, KindIQ2S} {
		if !IsGGMLKind(k) {
			t.Errorf("IsGGMLKind(%q) = false", k)
		}
	}
	if IsGGMLKind(KindQ4K) || IsGGMLKind(KindInt4) {
		t.Error("IsGGMLKind true for a non-native kind")
	}
}
