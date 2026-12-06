//go:build amd64

package linalg

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

var ks18Kernels = []struct {
	name string
	fn   func(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)
}{{"b8", dotW4A8Tile4RowB8AVX2}, {"sh4", dotW4A8Tile4RowB8Sh4AVX2}, {"sh2", dotW4A8Tile4RowB8Sh2AVX2}, {"sh1", dotW4A8Tile4RowB8Sh1AVX2}}

// TestW4A8ByteTile_bitIdentical asserts that the byte tile gives every output bit the int16 tile gives, and the
// M = 1 dot (dotW4A8) gives, on random rows and at the saturating ends: activations at -128 and 127 against
// nibbles 0 and 15 (weights -8 and 7), on a ragged K and over several panels.
func TestW4A8ByteTile_bitIdentical(t *testing.T) {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL {
		t.Skip("the AVX2 tile does not run on this host")
	}
	r := rand.New(rand.NewPCG(17, 19))
	type fill struct {
		name  string
		act   func(int) int8
		wbyte func(int) byte
	}
	fills := []fill{
		{"random", func(int) int8 { return int8(r.IntN(256) - 128) }, func(int) byte { return byte(r.IntN(256)) }},
		{"min-act max-w", func(int) int8 { return -128 }, func(int) byte { return 0xFF }},
		{"min-act min-w", func(int) int8 { return -128 }, func(int) byte { return 0x00 }},
		{"max-act min-w", func(int) int8 { return 127 }, func(int) byte { return 0x00 }},
		{"alternating", func(i int) int8 { return [2]int8{-128, 127}[i&1] }, func(i int) byte { return [2]byte{0x0F, 0xF0}[i&1] }},
	}
	for _, f := range fills {
		for _, sh := range []struct{ M, K, N, panelRows int }{{4, 32, 1, 4}, {13, 96 + 5, 7, 8}, {64, 1536, 5, 12}, {40, 4864, 3, 1 << 20}} {
			M, K, N := sh.M, sh.K, sh.N
			nGroups, bpr := groupsFor(K, 32)
			aq := make([]int8, M*K)
			for i := range aq {
				aq[i] = f.act(i)
			}
			aScales := make([]float32, M)
			for i := range aScales {
				aScales[i] = float32(r.Float64())*0.02 + 0.001
			}
			aScales[M/2] = 0
			w4 := make([]byte, N*bpr)
			for i := range w4 {
				w4[i] = f.wbyte(i)
			}
			wScales := make([]float32, N*nGroups)
			for i := range wScales {
				wScales[i] = float32(r.NormFloat64()) * 0.01
			}
			run := func(off bool) []float32 {
				defer func() { w4a8ByteTileOff = false }()
				w4a8ByteTileOff = off
				out := make([]float32, M*N)
				for i := range out {
					out[i] = -1
				}
				if n := w4a8TileRowsPanel(aq, aScales, w4, wScales, out, M, K, N, 32, nGroups, bpr, 0, N, sh.panelRows*K); n != M&^3 {
					t.Fatalf("%s M=%d K=%d: took %d rows, want %d", f.name, M, K, n, M&^3)
				}
				return out
			}
			w16 := run(true)
			var b8 []float32
			for _, kern := range ks18Kernels {
				w4a8ByteKernel = kern.fn
				b8 = run(false)
				w4a8ByteKernel = dotW4A8Tile4RowB8AVX2
				for i := range b8 {
					if math.Float32bits(b8[i]) != math.Float32bits(w16[i]) {
						t.Fatalf("%s %s M=%d K=%d N=%d: dst[%d] byte tile %v, int16 tile %v", kern.name, f.name, M, K, N, i, b8[i], w16[i])
					}
				}
			}
			for i := range M &^ 3 {
				for j := range N {
					want := float32(0)
					if aScales[i] != 0 {
						want = dotW4A8(aq[i*K:i*K+K], w4[j*bpr:j*bpr+bpr], wScales[j*nGroups:j*nGroups+nGroups], 32, K) * aScales[i]
					}
					if got := b8[i*N+j]; math.Float32bits(got) != math.Float32bits(want) {
						t.Fatalf("%s M=%d K=%d: dst[%d,%d] byte tile %v, dotW4A8 %v", f.name, M, K, i, j, got, want)
					}
				}
			}
			for i := (M &^ 3) * N; i < M*N; i++ {
				if b8[i] != -1 {
					t.Fatalf("%s M=%d: the tile wrote remainder row output %d", f.name, M, i)
				}
			}
		}
	}
}

// BenchmarkW4A8ByteTile is BenchmarkMatmulBTW4A8TilePrefill's shapes (the 1.5B's gate, K 1,536 N 8,960, and down,
// K 8,960 N 1,536) at M = 512, with the int16 tile (w16) and the byte tile (b8), on one worker and on 16.
func BenchmarkW4A8ByteTile(b *testing.B) {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL {
		b.Skip("the AVX2 tile does not run on this host")
	}
	rng := rand.New(rand.NewPCG(41, 47))
	for _, sh := range []struct {
		name string
		K, N int
	}{{"gate", 1536, 8960}, {"down", 8960, 1536}} {
		w := make([]float32, sh.N*sh.K)
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		packed, wScales := QuantizeGroupsInt4(w, sh.N, sh.K, 32)
		const M = 512
		a := make([]float32, M*sh.K)
		for i := range a {
			a[i] = float32(rng.NormFloat64())
		}
		dst := make([]float32, M*sh.N)
		for _, arm := range []string{"w16", "b8"} {
			for _, workers := range []int{1, 16} {
				b.Run(sh.name+"/"+arm+"/w"+map[int]string{1: "1", 16: "16"}[workers], func(b *testing.B) {
					defer func() { w4a8ByteTileOff = false }()
					w4a8ByteTileOff = arm == "w16"
					var ws Workspace
					ws.SetWorkers(workers)
					b.ResetTimer()
					for b.Loop() {
						matmulBTW4A8Into(&ws, a, packed, wScales, dst, M, sh.K, sh.N, 32)
					}
					macs := int64(M) * int64(sh.K) * int64(sh.N)
					b.ReportMetric(float64(macs)/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "GMAC/s")
				})
			}
		}
	}
}
