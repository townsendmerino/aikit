package linalg

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
	"time"
)

// BenchmarkQ8_0_vsInt8ABBA compares KindQ8_0 against KindInt8 (W8A8) with per-32 activation groups
// (as goinfer runs it) and under KindInt8's default per-row activation group, interleaved A B B A
// in one process. Run with:
//
//	GOWORK=off go test -run=^$ -bench=BenchmarkQ8_0_vsInt8ABBA -benchtime=1x -v ./linalg/
func BenchmarkQ8_0_vsInt8ABBA(b *testing.B) {
	rng := rand.New(rand.NewPCG(80, 99))
	type shapeSpec struct {
		name  string
		K, N  int
		bank  int // number of distinct weight matrices rotated so out-of-cache stays cold
		reps  int // calls per timed cell
		pairs int // A B B A pairs
	}
	shapes := []shapeSpec{
		// In-cache (~1 MiB per weight matrix)
		{name: "in-cache_1024x1024", K: 1024, N: 1024, bank: 1, reps: 20, pairs: 10},
		// Out-of-cache (4 × ~18.9 MiB = ~75 MiB, well past M1 Pro's 12 MiB L2)
		{name: "cold_2048x9216", K: 2048, N: 9216, bank: 4, reps: 4, pairs: 10},
	}
	Ms := []int{1, 8}
	widths := []struct {
		name    string
		workers int
		thr     int
	}{
		{"1T", 1, 1 << 60},
		{fmt.Sprintf("%dT", runtime.NumCPU()), 0, 1},
	}

	b.Logf("Q8_0Native=%v KQuantNative=%v GOARCH=%s NumCPU=%d", Q8_0Native(), KQuantNative(), runtime.GOARCH, runtime.NumCPU())

	for _, sh := range shapes {
		// Build weight banks for Q8_0, Int8 (per-32 actGroup), and Int8 (default actGroup).
		q80Bank := make([]WeightMat, sh.bank)
		i8g32Bank := make([]WeightMat, sh.bank)
		i8defBank := make([]WeightMat, sh.bank)
		for bi := range sh.bank {
			raw := q8_0TestRows(rng, sh.N, sh.K)
			w80, err := WrapQ8_0(raw, sh.N, sh.K)
			if err != nil {
				b.Fatal(err)
			}
			q80Bank[bi] = w80

			q8 := make([]int8, sh.N*sh.K)
			sc := make([]float32, sh.N)
			for i := range q8 {
				q8[i] = int8(rng.IntN(255) - 127)
			}
			for i := range sc {
				sc[i] = float32(rng.Float64()*0.05 + 0.001)
			}
			w32 := WrapInt8(q8, sc, sh.N, sh.K, true)
			w32.SetActQuantGroup(32)
			i8g32Bank[bi] = w32
			i8defBank[bi] = WrapInt8(q8, sc, sh.N, sh.K, true)
		}

		for _, M := range Ms {
			a := make([]float32, M*sh.K)
			for i := range a {
				a[i] = float32(rng.NormFloat64())
			}
			dst := make([]float32, M*sh.N)

			for _, wd := range widths {
				var ws Workspace
				ws.SetThreshold(wd.thr)
				if wd.workers > 0 {
					ws.SetWorkers(wd.workers)
				}

				reps := sh.reps
				if M >= 8 && sh.bank > 1 {
					reps = 2
				}
				timeArm := func(bank []WeightMat, idx *int) float64 {
					t0 := time.Now()
					for range reps {
						w := &bank[*idx%len(bank)]
						*idx++
						w.MatmulBTInto(&ws, a, dst, M)
					}
					return float64(time.Since(t0).Nanoseconds()) / float64(reps) / 1e6 // ms/op
				}

				// Warmup all three arms.
				idx := 0
				timeArm(q80Bank, &idx)
				timeArm(i8g32Bank, &idx)
				timeArm(i8defBank, &idx)

				// Interleaved A B B A (A = Q8_0, B = Int8 per-32), plus default-group Int8 per pair.
				q80Ms := make([]float64, sh.pairs)
				i8g32Ms := make([]float64, sh.pairs)
				i8defMs := make([]float64, sh.pairs)
				ratios := make([]float64, sh.pairs)
				wins := 0
				for p := range sh.pairs {
					a1 := timeArm(q80Bank, &idx)
					b1 := timeArm(i8g32Bank, &idx)
					b2 := timeArm(i8g32Bank, &idx)
					a2 := timeArm(q80Bank, &idx)
					c1 := timeArm(i8defBank, &idx)

					am := 0.5 * (a1 + a2)
					bm := 0.5 * (b1 + b2)
					q80Ms[p] = am
					i8g32Ms[p] = bm
					i8defMs[p] = c1
					ratios[p] = am / bm // >1 means Q8_0 slower than Int8(g32)
					if am < bm {
						wins++
					}
				}
				med := func(xs []float64) float64 {
					cp := slices.Clone(xs)
					slices.Sort(cp)
					m := len(cp)
					if m%2 == 1 {
						return cp[m/2]
					}
					return 0.5 * (cp[m/2-1] + cp[m/2])
				}
				medA := med(q80Ms)
				medB := med(i8g32Ms)
				medC := med(i8defMs)
				medR := med(ratios)
				_ = math.IsNaN(medR)
				b.Logf("%-18s M=%-2d %-3s | Q8_0=%.3f ms  Int8(g32)=%.3f ms  Int8(def)=%.3f ms | Q8_0/Int8(g32)=%.3fx (Q8_0 faster %d/%d)",
					sh.name, M, wd.name, medA, medB, medC, medR, wins, sh.pairs)
			}
		}
	}
}
