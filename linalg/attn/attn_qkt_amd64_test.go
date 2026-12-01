//go:build amd64

package attn

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/internal/cpufeat"
)

func qktWiden(q []float32) []float64 {
	w := make([]float64, len(q))
	for i, v := range q {
		w[i] = float64(v)
	}
	return w
}

// TestQkAcc64AVX16T_matchesAVX16AndGo pins both sketch kernels bit for bit against qkAcc64AVX16 and the Go loop, over head dims,
// strides (contiguous, padded, 4 KiB-aliasing) and values with a wide exponent range.
func TestQkAcc64AVX16T_matchesAVX16AndGo(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("no AVX2")
	}
	rng := rand.New(rand.NewPCG(7, 11))
	// "cancel" data makes the order of adds visible after the f32 narrowing: q is all ones and each key element is +2^30, -2^30
	// or a small value, so whether a small term survives depends on whether it meets a partial sum of 0 or of ±k·2^30.
	for _, cancel := range []bool{false, true} {
		for _, K := range []int{4, 16, 64, 96, 128, 256} {
			for _, extra := range []int{0, 4, 16, 3072} {
				stride := K + extra
				const N = 64
				rows := make([]float32, (N-1)*stride+K)
				for i := range rows {
					rows[i] = float32(rng.NormFloat64() * math.Exp2(float64(rng.IntN(40)-20)))
					if cancel {
						switch rng.IntN(3) {
						case 0:
							rows[i] = 1 << 30
						case 1:
							rows[i] = -(1 << 30)
						default:
							rows[i] = float32(rng.Float64())
						}
					}
				}
				q := make([]float32, K)
				for i := range q {
					q[i] = float32(rng.NormFloat64() * math.Exp2(float64(rng.IntN(40)-20)))
					if cancel {
						q[i] = 1
					}
				}
				qw := qktWiden(q)
				want := make([]float32, N)
				MatmulQKAcc64(q, rows, want, 1, K, N, 0, stride) // reference: AVX16/AVX4 dispatch or Go, all bit-identical
				goRef := make([]float32, N)
				for j := range N {
					var s float64
					for d := range K {
						s += float64(q[d]) * float64(rows[j*stride+d])
					}
					goRef[j] = float32(s)
				}
				got := make([]float32, N)
				qkAcc64AVX16T(&qw[0], &rows[0], stride*4, K/4, N/16, &got[0])
				for j := range N {
					if math.Float32bits(got[j]) != math.Float32bits(goRef[j]) || math.Float32bits(want[j]) != math.Float32bits(goRef[j]) {
						t.Fatalf("T K=%d stride=%d key %d: got %x, go %x, dispatch %x", K, stride, j, math.Float32bits(got[j]), math.Float32bits(goRef[j]), math.Float32bits(want[j]))
					}
				}
				tiles := qktTile(rows, K, stride, N)
				clear(got)
				qkAcc64AVX32Tiled(&qw[0], &tiles[0], K, N/32, &got[0])
				for j := range N {
					if math.Float32bits(got[j]) != math.Float32bits(goRef[j]) {
						t.Fatalf("tiled K=%d stride=%d key %d: got %x, go %x", K, stride, j, math.Float32bits(got[j]), math.Float32bits(goRef[j]))
					}
				}
				if K%16 == 0 {
					clear(got)
					qkAcc64AVX16TP(&qw[0], &rows[0], stride*4, K/16, N/16, &got[0])
					for j := range N {
						if math.Float32bits(got[j]) != math.Float32bits(goRef[j]) {
							t.Fatalf("TP K=%d stride=%d key %d: got %x, go %x", K, stride, j, math.Float32bits(got[j]), math.Float32bits(goRef[j]))
						}
					}
				}
			}
		}
	}
}

// BenchmarkQkAcc64Transpose times today's 16-key kernel against the sketch (T) and the sketch with prefetch (TP), one thread.
// "resident": one head of 3,904 keys, re-read every call (hot in L2/L3, the GQA case). "streamed": 262,144 keys at hd 128 contiguous
// (128 MiB, the census shape P47k), walked a 3,904-key window at a time so each call reads cold rows. Sub-benchmarks run k16, T, TP, then the tiled layout (mechanism D) on the same keys.
// SetBytes is the key bytes read per call, so MB/s is comparable to the census's GB/s.
func BenchmarkQkAcc64Transpose(b *testing.B) {
	if !cpufeat.HasAVX2 {
		b.Skip("no AVX2")
	}
	const N = 3904
	type shape struct {
		name      string
		K, stride int
		total     int // keys in the buffer
	}
	shapes := []shape{
		{"resident/hd64/s128", 64, 128, N},   // 0.5B: 2 KV heads × 64
		{"resident/hd128/s256", 128, 256, N}, // 1.5B: 2 KV heads × 128
		{"resident/hd96/s3088", 96, 3088, N}, // Phi-3 f32, padded row
		{"resident/hd128/s512", 128, 512, N}, // 7B / gpt-oss f32 row (2 KiB): 8 of 16 rows per L1 set (mechanism E)
		{"resident/hd128/s528", 128, 528, N}, // the same padded by 64 B
		{"streamed/hd128/s128", 128, 128, 262144},
	}
	for _, sh := range shapes {
		rng := rand.New(rand.NewPCG(3, 5))
		rows := make([]float32, (sh.total-1)*sh.stride+sh.K)
		for i := range rows {
			rows[i] = float32(rng.NormFloat64())
		}
		q := make([]float32, sh.K)
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		qw := qktWiden(q)
		dst := make([]float32, N)
		windows := sh.total / N
		run := func(name string, f func(base int)) {
			b.Run(fmt.Sprintf("%s/%s", sh.name, name), func(b *testing.B) {
				b.SetBytes(int64(N * sh.K * 4))
				w := 0
				for range b.N {
					f(w * N * sh.stride)
					if w++; w == windows {
						w = 0
					}
				}
			})
		}
		run("1-k16", func(base int) { qkAcc64AVX16(&q[0], &rows[base], sh.stride*4, sh.K/4, N/16, &dst[0]) })
		run("2-T", func(base int) { qkAcc64AVX16T(&qw[0], &rows[base], sh.stride*4, sh.K/4, N/16, &dst[0]) })
		run("3-TP", func(base int) { qkAcc64AVX16TP(&qw[0], &rows[base], sh.stride*4, sh.K/16, N/16, &dst[0]) })
		if sh.stride != 512 && sh.stride != 528 { // the tiled layout has no row stride: one tiled run per head shape
			tiles := qktTile(rows, sh.K, sh.stride, windows*N)
			b.Run(fmt.Sprintf("%s/4-tiled", sh.name), func(b *testing.B) {
				b.SetBytes(int64(N * sh.K * 4))
				w := 0
				for range b.N {
					qkAcc64AVX32Tiled(&qw[0], &tiles[w*N*sh.K], sh.K, N/32, &dst[0])
					if w++; w == windows {
						w = 0
					}
				}
			})
		}
	}
}
