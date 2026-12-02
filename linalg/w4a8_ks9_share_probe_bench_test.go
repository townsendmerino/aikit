package linalg

import (
	"fmt"
	"math/rand/v2"
	"sync"
	"testing"
)

// BenchmarkKS9SharedTile runs the canonical W4A8 span (w4a8Span: the AVX2 tile on amd64) on W goroutines that
// never meet between spans, so nothing but what they share differs between the modes:
//
//   - small: private everything, 8 activation rows: the 12 KB panel stays in L1
//   - private: private everything, 512 rows: the 786 KB panel streams past a 512 KB L2 from L3
//   - panel: as private, but all goroutines read one activation panel
//   - out: as panel, and all write one output matrix, in adjacent bands of 72 columns, the grain an
//     N = 8960 projection gets at 32 workers (band edges fall inside a 64-byte line)
//   - outline: as out, in bands of 80 columns, whose edges fall on lines
//
// Each private set is about 1 MB, so 16 of them fit a 32 MiB L3 and the private modes do not become DRAM
// tests. K = 1536 throughout, the 1.5B's gate and up. GMAC/s is the total over the goroutines.
func BenchmarkKS9SharedTile(b *testing.B) {
	const K, group = 1536, 32
	nGroups, bpr := groupsFor(K, group)
	type input struct {
		aq      []int8
		aScales []float32
	}
	act := func(M int, seed uint64) input {
		r := rand.New(rand.NewPCG(seed, 1))
		in := input{make([]int8, M*K), make([]float32, M)}
		for i := range in.aq {
			in.aq[i] = int8(r.IntN(255) - 127)
		}
		for i := range in.aScales {
			in.aScales[i] = 0.01
		}
		return in
	}
	for _, mode := range []string{"small", "private", "panel", "out", "outline"} {
		M, cols := 512, 72
		switch mode {
		case "small":
			M = 8
		case "outline":
			cols = 80
		}
		for _, W := range []int{1, 8, 12, 16, 20, 24, 32} {
			b.Run(fmt.Sprintf("%s/W%d", mode, W), func(b *testing.B) {
				sharedAct, sharedOut := mode != "small" && mode != "private", mode == "out" || mode == "outline"
				one := act(M, 7)
				outN := cols
				var out []float32
				if sharedOut {
					outN = W * cols
					out = make([]float32, M*outN)
				}
				var ready, done sync.WaitGroup
				ready.Add(W)
				done.Add(W)
				start := make(chan struct{})
				for w := range W {
					go func() {
						defer done.Done()
						in, dst, col0 := one, out, w*cols
						if !sharedAct {
							in = act(M, uint64(w))
						}
						if !sharedOut {
							dst, col0 = make([]float32, M*cols), 0
						}
						r := rand.New(rand.NewPCG(uint64(w), 2))
						w4, scales := make([]byte, cols*bpr), make([]float32, cols*nGroups)
						for i := range w4 {
							w4[i] = byte(r.IntN(256))
						}
						for i := range scales {
							scales[i] = 0.001
						}
						ready.Done()
						<-start
						for range b.N {
							// dst[col0:] shifts the span's column 0 to this goroutine's band of the shared output.
							w4a8Span(in.aq, in.aScales, w4, scales, dst[col0:], M, K, outN, group, nGroups, bpr, 0, cols)
						}
					}()
				}
				ready.Wait()
				b.ResetTimer()
				close(start)
				done.Wait()
				b.StopTimer()
				b.ReportMetric(float64(b.N)*float64(W)*float64(M*K*cols)/float64(b.Elapsed().Nanoseconds()), "GMAC/s")
			})
		}
	}
}
