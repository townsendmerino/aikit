package linalg

import (
	"encoding/hex"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/internal/guardmem"
	"github.com/townsendmerino/aikit/v2/internal/half"
)

// q8_0TestRows builds rows×cols of valid Q8_0 blocks: d normal finite f16 (both signs), q random int8.
func q8_0TestRows(r *rand.Rand, rows, cols int) []byte {
	raw := make([]byte, rows*Q8_0RowBytes(cols))
	for b := 0; b < len(raw); b += q8_0BlockBytes {
		blk := raw[b : b+q8_0BlockBytes]
		h := uint16(9+r.IntN(7))<<10 | uint16(r.IntN(1024))
		if r.IntN(2) == 0 {
			h |= 0x8000
		}
		blk[0], blk[1] = byte(h), byte(h>>8)
		for i := range q8_0BlockElems {
			blk[2+i] = byte(r.IntN(256))
		}
	}
	return raw
}

// q8_0NaiveMatmul is an independent naive reference for Q8_0 matmul using the exact specified
// arithmetic (per-32 int8 activations, exact int32 group dot, 8-lane non-FMA float32 accumulation
// and ((l0+l4)+(l2+l6))+((l1+l5)+(l3+l7)) tree reduction).
func q8_0NaiveMatmul(raw []byte, a []float32, M, K, N int) []float32 {
	nG := K / 32
	aq := make([]int8, M*K)
	aS := make([]float32, M*nG)
	QuantizeActivationsGroupedInto(aq, aS, a, M, K, 32)
	rb := nG * 34
	dst := make([]float32, M*N)
	for m := range M {
		for n := range N {
			row := raw[n*rb : (n+1)*rb]
			var l [8]float32
			for g := range nG {
				blk := row[g*34 : (g+1)*34]
				d := half.ToF32(uint16(blk[0]) | uint16(blk[1])<<8)
				var s int32
				for k := range 32 {
					s += int32(int8(blk[2+k])) * int32(aq[m*K+g*32+k])
				}
				sc := float32(aS[m*nG+g] * d)
				term := float32(sc * float32(s))
				l[g%8] = float32(l[g%8] + term)
			}
			dst[m*N+n] = ((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))
		}
	}
	return dst
}

// TestQ8_0_rowMatchesGolden verifies WeightMat.Row is bit-identical to the gguf-py Q8_0 golden
// (covering normal positive/negative, zero, subnormal and largest finite d, and q = -128..127).
func TestQ8_0_rowMatchesGolden(t *testing.T) {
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
	raw, err := hex.DecodeString(gdoc.RawHex)
	if err != nil {
		t.Fatal(err)
	}
	// 2 rows × 96 cols (3 blocks per row, catching any 256-weight assumption).
	w, err := WrapQ8_0(raw, 2, 96)
	if err != nil {
		t.Fatal(err)
	}
	if w.Kind() != KindQ8_0 {
		t.Fatalf("Kind() = %q, want %q", w.Kind(), KindQ8_0)
	}
	row := make([]float32, 96)
	for r := range 2 {
		w.Row(r, row)
		for k := range 96 {
			want := gdoc.F32Bits[r*96+k]
			if got := math.Float32bits(row[k]); got != want {
				t.Fatalf("Row(%d)[%d] = %#08x, want %#08x", r, k, got, want)
			}
		}
	}
}

// TestQ8_0_kernelMatchesGo verifies dotQ8_0 is bit-identical to dotQ8_0Go across random and
// extreme blocks (zero, negative zero, negative, subnormal and largest finite d; q = -128 against
// -127, 127, 0 and 1).
func TestQ8_0_kernelMatchesGo(t *testing.T) {
	rng := rand.New(rand.NewPCG(80, 1))
	for _, nG := range []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 17, 31, 32, 64, 65} {
		K := nG * q8_0BlockElems
		row := q8_0TestRows(rng, 1, K)
		aq := make([]int8, K)
		aS := make([]float32, nG)
		for i := range aq {
			aq[i] = int8(rng.IntN(255) - 127)
		}
		for g := range aS {
			aS[g] = float32(rng.NormFloat64())
		}
		got, want := dotQ8_0(row, aq, aS, K), dotQ8_0Go(row, aq, aS, K)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("nG=%d: dotQ8_0=%v (%#08x), dotQ8_0Go=%v (%#08x)", nG, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}

	// Extreme d values: +0, -0, +subnormal, -subnormal, -1, +1, +max finite, -max finite.
	extremeDs := []uint16{0x0000, 0x8000, 0x0001, 0x8001, 0xBC00, 0x3C00, 0x7BFF, 0xFBFF}
	// Edge q = -128 against the ends of the activation range and 0.
	edgeActs := []int8{-127, 127, 0, 1}
	for _, nG := range []int{1, 3, 4, 5, 7, 8, 9, 12} {
		K := nG * q8_0BlockElems
		row := make([]byte, nG*q8_0BlockBytes)
		aq := make([]int8, K)
		aS := make([]float32, nG)
		for g := range nG {
			h := extremeDs[g%len(extremeDs)]
			row[g*q8_0BlockBytes] = byte(h)
			row[g*q8_0BlockBytes+1] = byte(h >> 8)
			av := edgeActs[g%len(edgeActs)]
			for k := range q8_0BlockElems {
				row[g*q8_0BlockBytes+2+k] = 0x80 // int8(-128)
				aq[g*q8_0BlockElems+k] = av
			}
			aS[g] = float32(g%5-2) * 0.125
		}
		got, want := dotQ8_0(row, aq, aS, K), dotQ8_0Go(row, aq, aS, K)
		if math.Float32bits(got) != math.Float32bits(want) {
			t.Fatalf("extreme nG=%d: dotQ8_0=%v (%#08x), dotQ8_0Go=%v (%#08x)", nG, got, math.Float32bits(got), want, math.Float32bits(want))
		}
	}
}

// TestQ8_0_matmulBitIdenticalToNaive checks MatmulBT, MatmulBTInto (serial and parallel) and
// MatmulBTBatchInto against the independent naive loop across M, K and N, including K=32 and K=96.
func TestQ8_0_matmulBitIdenticalToNaive(t *testing.T) {
	rng := rand.New(rand.NewPCG(80, 2))
	Ms := []int{1, 2, 3, 4, 5, 8, 70}
	Ks := []int{32, 64, 96, 160, 192, 224, 256, 2048}
	Ns := []int{1, 7, 129}

	for _, K := range Ks {
		for _, N := range Ns {
			raw := q8_0TestRows(rng, N, K)
			w, err := WrapQ8_0(raw, N, K)
			if err != nil {
				t.Fatal(err)
			}
			for _, M := range Ms {
				// Skip the largest redundant combinations to keep test fast while still hitting every M, K, N.
				if K == 2048 && N == 129 && M != 1 && M != 8 {
					continue
				}
				a := make([]float32, M*K)
				for i := range a {
					a[i] = float32(rng.NormFloat64())
				}
				want := q8_0NaiveMatmul(raw, a, M, K, N)

				// MatmulBT (default)
				gotBT := make([]float32, M*N)
				w.MatmulBT(a, gotBT, M)

				// MatmulBTInto serial
				var wsSer Workspace
				wsSer.SetThreshold(1 << 60)
				gotSer := make([]float32, M*N)
				w.MatmulBTInto(&wsSer, a, gotSer, M)

				// MatmulBTInto parallel (forced fan-out)
				var wsPar Workspace
				wsPar.SetThreshold(1)
				wsPar.SetWorkers(4)
				gotPar := make([]float32, M*N)
				w.MatmulBTInto(&wsPar, a, gotPar, M)

				// Workspace with a non-32 actGroup must still use per-32 for Q8_0.
				var wsGrp Workspace
				wsGrp.SetActQuantGroup(128)
				gotGrp := make([]float32, M*N)
				w.MatmulBTInto(&wsGrp, a, gotGrp, M)

				for i := range want {
					wb := math.Float32bits(want[i])
					if gb := math.Float32bits(gotBT[i]); gb != wb {
						t.Fatalf("M=%d K=%d N=%d MatmulBT[%d]=%#08x want %#08x", M, K, N, i, gb, wb)
					}
					if gb := math.Float32bits(gotSer[i]); gb != wb {
						t.Fatalf("M=%d K=%d N=%d serial[%d]=%#08x want %#08x", M, K, N, i, gb, wb)
					}
					if gb := math.Float32bits(gotPar[i]); gb != wb {
						t.Fatalf("M=%d K=%d N=%d parallel[%d]=%#08x want %#08x", M, K, N, i, gb, wb)
					}
					if gb := math.Float32bits(gotGrp[i]); gb != wb {
						t.Fatalf("M=%d K=%d N=%d actGroup=128[%d]=%#08x want %#08x", M, K, N, i, gb, wb)
					}
				}
			}
		}
	}

	// Batch equals one by one, both serial and parallel.
	for _, K := range []int{32, 96, 256} {
		w0, _ := WrapQ8_0(q8_0TestRows(rng, 17, K), 17, K)
		w1, _ := WrapQ8_0(q8_0TestRows(rng, 31, K), 31, K)
		w2, _ := WrapQ8_0(q8_0TestRows(rng, 64, K), 64, K)
		for _, M := range []int{1, 5, 8} {
			a := make([]float32, M*K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			var wsRef Workspace
			ref0, ref1, ref2 := make([]float32, M*17), make([]float32, M*31), make([]float32, M*64)
			w0.MatmulBTInto(&wsRef, a, ref0, M)
			w1.MatmulBTInto(&wsRef, a, ref1, M)
			w2.MatmulBTInto(&wsRef, a, ref2, M)

			for _, thr := range []int{1 << 60, 1} {
				var ws Workspace
				ws.SetThreshold(thr)
				d0, d1, d2 := make([]float32, M*17), make([]float32, M*31), make([]float32, M*64)
				MatmulBTBatchInto(&ws, a, M, []BatchOp{
					{W: &w0, Dst: d0},
					{W: &w1, Dst: d1},
					{W: &w2, Dst: d2},
				})
				for opi, pair := range [][2][]float32{{d0, ref0}, {d1, ref1}, {d2, ref2}} {
					for i := range pair[0] {
						if math.Float32bits(pair[0][i]) != math.Float32bits(pair[1][i]) {
							t.Fatalf("batch K=%d M=%d thr=%d op=%d [%d]: got %#08x, want %#08x",
								K, M, thr, opi, i, math.Float32bits(pair[0][i]), math.Float32bits(pair[1][i]))
						}
					}
				}
			}
		}
	}
}

// TestQ8_0_noCopyAndReadOnlyGuardPage verifies WrapQ8_0 aliases raw without copying or writing,
// and runs MatmulBTInto and Row over a read-only mapping ending at a guard page.
func TestQ8_0_noCopyAndReadOnlyGuardPage(t *testing.T) {
	rng := rand.New(rand.NewPCG(80, 3))
	gm := guardmem.New(t)
	for _, K := range []int{32, 96, 256} {
		const N = 13
		heapRaw := q8_0TestRows(rng, N, K)
		guardedRaw := guardmem.EndCopy(gm, "q8_0", heapRaw)

		w, err := WrapQ8_0(guardedRaw, N, K)
		if err != nil {
			t.Fatal(err)
		}
		gotRaw, ok := w.Q8_0()
		if !ok {
			t.Fatal("Q8_0() ok=false")
		}
		if unsafe.SliceData(gotRaw) != unsafe.SliceData(guardedRaw) {
			t.Fatal("Q8_0() returned a copy instead of aliasing wrapped slice")
		}

		// Row over read-only mapping ending at guard page.
		rowGot, rowWant := make([]float32, K), make([]float32, K)
		wHeap, _ := WrapQ8_0(heapRaw, N, K)
		wHeap.Row(N-1, rowWant)
		if f := gm.Run("Q8_0.Row", func() { w.Row(N-1, rowGot) }); f != nil {
			t.Fatalf("K=%d Row faulted on read-only guarded mapping: %v", K, f)
		}
		for i := range rowWant {
			if math.Float32bits(rowGot[i]) != math.Float32bits(rowWant[i]) {
				t.Fatalf("K=%d Row[%d] mismatch", K, i)
			}
		}

		// MatmulBTInto over read-only mapping ending at guard page.
		for _, M := range []int{1, 5} {
			a := make([]float32, M*K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			var ws Workspace
			ws.SetThreshold(1 << 60)
			dstGot, dstWant := make([]float32, M*N), make([]float32, M*N)
			wHeap.MatmulBTInto(&ws, a, dstWant, M)
			if f := gm.Run("Q8_0.MatmulBTInto", func() { w.MatmulBTInto(&ws, a, dstGot, M) }); f != nil {
				t.Fatalf("K=%d M=%d MatmulBTInto faulted on read-only guarded mapping: %v", K, M, f)
			}
			for i := range dstWant {
				if math.Float32bits(dstGot[i]) != math.Float32bits(dstWant[i]) {
					t.Fatalf("K=%d M=%d dst[%d] mismatch", K, M, i)
				}
			}
		}
	}
}

// TestQ8_0_zeroAlloc verifies MatmulBTInto and MatmulBTBatchInto allocate nothing through a warm Workspace.
func TestQ8_0_zeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewPCG(80, 4))
	const (
		M = 1
		K = 256
		N = 64
	)
	w0, err := WrapQ8_0(q8_0TestRows(rng, N, K), N, K)
	if err != nil {
		t.Fatal(err)
	}
	w1, err := WrapQ8_0(q8_0TestRows(rng, N, K), N, K)
	if err != nil {
		t.Fatal(err)
	}
	a := make([]float32, M*K)
	dst0, dst1 := make([]float32, M*N), make([]float32, M*N)
	var ws Workspace
	ws.SetThreshold(1 << 60)

	w0.MatmulBTInto(&ws, a, dst0, M) // warm
	allocs := testing.AllocsPerRun(50, func() {
		w0.MatmulBTInto(&ws, a, dst0, M)
	})
	if allocs != 0 {
		t.Fatalf("MatmulBTInto warm workspace allocated %.1f times/op, want 0", allocs)
	}

	ops := []BatchOp{{W: &w0, Dst: dst0}, {W: &w1, Dst: dst1}}
	MatmulBTBatchInto(&ws, a, M, ops) // warm
	allocs = testing.AllocsPerRun(50, func() {
		MatmulBTBatchInto(&ws, a, M, ops)
	})
	if allocs != 0 {
		t.Fatalf("MatmulBTBatchInto warm workspace allocated %.1f times/op, want 0", allocs)
	}
}

// TestQ8_0_refusesBadShapesAndLengths verifies WrapQ8_0 refuses invalid shapes, non-32 cols and
// wrong byte lengths, and that Q8_0 stays out of ggmlFormats and other kind accessors.
func TestQ8_0_refusesBadShapesAndLengths(t *testing.T) {
	if IsGGMLKind(KindQ8_0) {
		t.Fatal("IsGGMLKind(KindQ8_0) = true, want false")
	}
	if _, err := WrapGGML(KindQ8_0, make([]byte, 34), 1, 32, 1); err == nil {
		t.Fatal("WrapGGML(KindQ8_0) succeeded, want error")
	}
	bad := []struct {
		name       string
		rows, cols int
		rawLen     int
	}{
		{"rows=0", 0, 32, 0},
		{"rows<0", -1, 32, 34},
		{"cols=0", 1, 0, 0},
		{"cols<0", 1, -32, 34},
		{"cols=1", 1, 1, 34},
		{"cols=16", 1, 16, 34},
		{"cols=31", 1, 31, 34},
		{"cols=33", 1, 33, 34},
		{"cols=48", 1, 48, 34},
		{"cols=255", 1, 255, 255},
		{"short raw", 2, 64, 2*68 - 1},
		{"long raw", 2, 64, 2*68 + 1},
	}
	for _, tc := range bad {
		if _, err := WrapQ8_0(make([]byte, tc.rawLen), tc.rows, tc.cols); err == nil {
			t.Errorf("%s: WrapQ8_0 succeeded, want error", tc.name)
		}
	}

	// Accessor exclusivity.
	w, err := WrapQ8_0(make([]byte, 34), 1, 32)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := w.Q4K(); ok {
		t.Error("Q4K() ok=true on Q8_0")
	}
	if _, ok := w.Q5K(); ok {
		t.Error("Q5K() ok=true on Q8_0")
	}
	if _, ok := w.Q6K(); ok {
		t.Error("Q6K() ok=true on Q8_0")
	}
	if _, _, _, ok := w.Int8(); ok {
		t.Error("Int8() ok=true on Q8_0")
	}
	if _, _, _, ok := w.GGML(); ok {
		t.Error("GGML() ok=true on Q8_0")
	}
	f32 := WrapF32(make([]float32, 32), 1, 32)
	if _, ok := f32.Q8_0(); ok {
		t.Error("Q8_0() ok=true on F32")
	}
}

// TestQ8_0_unknownKqKindPanics verifies kquantKind, kquantRow and matmulKQuant refuse an unknown
// kqKind instead of silently falling through to Q4_K.
func TestQ8_0_unknownKqKindPanics(t *testing.T) {
	bad := WeightMat{kq: make([]byte, 256), kqKind: 99, rows: 1, cols: 32}
	assertPanics := func(name string, fn func()) {
		t.Helper()
		defer func() {
			if recover() == nil {
				t.Errorf("%s did not panic on unknown kqKind", name)
			}
		}()
		fn()
	}
	assertPanics("Kind", func() { _ = bad.Kind() })
	assertPanics("Row", func() { bad.Row(0, make([]float32, 32)) })
	assertPanics("MatmulBTInto", func() { bad.MatmulBTInto(new(Workspace), make([]float32, 32), make([]float32, 1), 1) })
}

// TestQ8_0_tileSaturationEdge runs the tile and the one-row dot over the largest pair sums (every code ±128 or ±127
// against activations at ±127), where a saturating int16 step would show.
func TestQ8_0_tileSaturationEdge(t *testing.T) {
	const M, N = 9, 4
	for _, nG := range []int{1, 2, 3, 5, 7, 8, 9, 15, 16, 17} {
		K := nG * q8_0BlockElems
		raw := make([]byte, N*Q8_0RowBytes(K))
		qs := [N]int8{-128, 127, -127, -128}
		for n := range N {
			for g := range nG {
				blk := raw[n*Q8_0RowBytes(K)+g*q8_0BlockBytes:]
				blk[0], blk[1] = 0x55, 0x2E+byte(g%8) // finite, with low mantissa bits set
				for k := range q8_0BlockElems {
					blk[2+k] = byte(qs[n])
				}
			}
		}
		a := make([]float32, M*K)
		for i := range a {
			a[i] = 1 + float32(i/K)
			if (i/K)&1 == 1 {
				a[i] = -a[i]
			}
		}
		w, err := WrapQ8_0(raw, N, K)
		if err != nil {
			t.Fatal(err)
		}
		got, want := make([]float32, M*N), q8_0NaiveMatmul(raw, a, M, K, N)
		w.MatmulBTInto(new(Workspace), a, got, M)
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("nG=%d m=%d n=%d: got %v, want %v", nG, i/N, i%N, got[i], want[i])
			}
		}
	}
}

// TestQ8_0_activationCodesInRange holds the quantizer to the kernels' input range: no code is -128, for ordinary,
// infinite and NaN activations alike.
func TestQ8_0_activationCodesInRange(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	rows := [][]float32{{-1, 1}, {-inf, 1}, {inf, -inf}, {nan, -3}, {-1e-45, 1e-45}, {-math.MaxFloat32, 1}}
	for _, r := range rows {
		a := make([]float32, 64)
		for i := range a {
			a[i] = r[i%2]
		}
		aq, aS := make([]int8, 64), make([]float32, 2)
		QuantizeActivationsGroupedInto(aq, aS, a, 1, 64, 32)
		for i, c := range aq {
			if c == -128 {
				t.Fatalf("activation %v quantized to -128 (element %d)", a[i], i)
			}
		}
	}
}
