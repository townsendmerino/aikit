package linalg

import (
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

// TestWeightMat_concurrentSharedWeights: one set of WeightMats (every storage kind) shared by many goroutines, each with its own
// Workspace (always-parallel, so the pooled per-worker scratch and the fan-out are exercised), each also calling the workspace-less
// MatmulBT. Every result must be the bits a quiet serial call gives. Run with -race.
func TestWeightMat_concurrentSharedWeights(t *testing.T) {
	r := rand.New(rand.NewPCG(51, 52))
	const K, N = 256, 40
	w := make([]float32, N*K)
	for i := range w {
		w[i] = float32(r.NormFloat64())
	}
	type named struct {
		name string
		w    *WeightMat
	}
	var ws []named
	add := func(name string, wm WeightMat) { ws = append(ws, named{name, &wm}) }
	add("f32", WrapF32(w, N, K))
	add("q8", QuantizeInt8(w, N, K, false))
	add("w8a8", QuantizeInt8(w, N, K, true))
	g8 := QuantizeInt8(w, N, K, true)
	g8.SetActQuantGroup(32)
	add("w8a8/act32", g8)
	add("int4", QuantizeInt4(w, N, K, 32))
	i4 := QuantizeInt4(w, N, K, 32)
	i4.RepackInt4Row4()
	i4.RepackInt4SplitHalf()
	add("int4/repacked", i4)
	i4g := QuantizeInt4(w, N, K, 32)
	i4g.RepackInt4Row4()
	i4g.SetActQuantGroup(32)
	add("int4/repacked/act32", i4g)
	add("bf16", QuantizeBF16(w, N, K))
	add("f16", QuantizeF16(w, N, K))
	if q, err := WrapQ4K(q4kTestRows(r, N, K, false), N, K); err == nil {
		add("q4k", q)
	}
	if q, err := WrapQ6K(q6kTestRows(r, N, K, 0), N, K); err == nil {
		add("q6k", q)
	}
	if q, err := WrapQ8_0(q8_0TestRows(r, N, K), N, K); err == nil {
		add("q8_0", q)
	}
	Ms := []int{1, 2, 5, 9}
	a := make([]float32, 9*K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	// quiet serial references
	ref := map[string][]float32{}
	for _, nw := range ws {
		for _, M := range Ms {
			var s Workspace
			d := make([]float32, M*N)
			nw.w.MatmulBTInto(&s, a[:M*K], d, M)
			ref[nw.name+string(rune('0'+M))] = d
		}
	}
	const G = 8
	var wg sync.WaitGroup
	errs := make(chan string, G*4)
	for g := range G {
		wg.Go(func() {
			var s Workspace
			s.SetThreshold(0)
			s.SetWorkers(2 + g%3)
			for it := range 30 {
				nw := ws[(it+g)%len(ws)]
				M := Ms[(it/3+g)%len(Ms)]
				d := make([]float32, M*N)
				switch it % 3 {
				case 0:
					nw.w.MatmulBTInto(&s, a[:M*K], d, M)
				case 1:
					nw.w.MatmulBT(a[:M*K], d, M)
				case 2:
					d2 := make([]float32, M*N)
					MatmulBTBatchInto(&s, a[:M*K], M, []BatchOp{{W: nw.w, Dst: d}, {W: nw.w, Dst: d2}})
					for i := range d {
						if math.Float32bits(d[i]) != math.Float32bits(d2[i]) {
							select {
							case errs <- nw.name + ": the two ops of one batch disagree":
							default:
							}
							break
						}
					}
				}
				want := ref[nw.name+string(rune('0'+M))]
				for i := range d {
					if math.Float32bits(d[i]) != math.Float32bits(want[i]) {
						select {
						case errs <- nw.name + ": concurrent result differs from the quiet serial one":
						default:
						}
						break
					}
				}
			}
		})
	}
	wg.Wait()
	close(errs)
	seen := map[string]bool{}
	for e := range errs {
		if !seen[e] {
			seen[e] = true
			t.Error(e)
		}
	}
}
