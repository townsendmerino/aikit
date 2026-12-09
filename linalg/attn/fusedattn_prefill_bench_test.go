package attn

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// BenchmarkAttendTileFused_prefill times the fused tile at the shapes a causal prompt prefill calls it with: a tile of
// query rows somewhere in the prompt, each row reading the keys up to itself. ns/score divides by the scores the rows
// can see (the work the caller asked for), so keys computed and then masked count against the kernel.
//
// The tiles: "end" is the last rows of the prompt (nothing to trim, every block full); "mid" ends halfway through a key
// block; "head" is the first rows of a chunk, where most of the rectangle is masked.
func BenchmarkAttendTileFused_prefill(b *testing.B) {
	rng := rand.New(rand.NewPCG(11, 12))
	rv := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		return v
	}
	// Serial, as a head worker runs it: the fan-out is over heads and tiles, one level up.
	ws := &linalg.Workspace{}
	ws.SetThreshold(1 << 62)
	mm := ws.MatmulBT
	for _, c := range []struct {
		name               string
		hd, nKeys, kt, pos int // pos is the first row's position
	}{
		{"hd64/nk3900/end", 64, 3900, 512, 3388},
		{"hd64/nk3900/mid", 64, 3900, 512, 2304},
		{"hd64/nk2048/head", 64, 2048, 1024, 0},
		{"hd64/nk512/all", 64, 512, 512, 0},
		{"hd128/nk3900/end", 128, 3900, 512, 3388},
		{"hd128/nk512/all", 128, 512, 512, 0},
		{"hd96/nk512/all", 96, 512, 512, 0},
	} {
		qh, kh, vals := rv(c.kt*c.hd), rv(c.nKeys*c.hd), rv(c.nKeys*c.hd)
		vBlk := make([]float32, c.hd*c.nKeys)
		khG := make([]float32, c.nKeys*c.hd)
		GatherVBlockMajor(khG, vBlk, kh, vals, 0, c.hd, c.hd, c.nKeys)
		ch := make([]float32, c.kt*c.hd)
		lo, hi := make([]int, c.kt), make([]int, c.kt)
		scores := 0
		for i := range c.kt {
			hi[i] = c.pos + i
			scores += hi[i] + 1
		}
		sc := NewFusedAttnScratch(c.kt, c.hd)
		whole := &FusedAttnScratch{
			SBlk: make([]float32, c.kt*FusedAttnKeyBlock), Tmp: make([]float32, c.kt*c.hd), Acc: make([]float32, c.kt*c.hd),
			MRun: make([]float32, c.kt), LRun: make([]float32, c.kt),
		}
		scale := 1.0 / 8
		for _, e := range []struct {
			name string
			fn   func() bool
		}{
			{"f64exp", func() bool {
				return AttendTileFused(mm, qh, khG, vBlk, ch, sc, c.kt, c.hd, c.nKeys, scale, lo, hi)
			}},
			{"contract", func() bool {
				return AttendTileFusedContractExp(mm, qh, khG, vBlk, ch, sc, c.kt, c.hd, c.nKeys, scale, lo, hi)
			}},
			// The whole tile as one fold with full key blocks: what the row tiling and the trim are measured against.
			{"f64exp-untiled", func() bool {
				return attendTileFused(mm, qh, khG, vBlk, ch, whole, c.kt, c.hd, c.nKeys, scale, lo, hi,
					fusedOpts{rowTile: c.kt, keyAlign: fusedKeyAlign, trimMin: FusedAttnKeyBlock + 1})
			}},
		} {
			b.Run(fmt.Sprintf("%s/%s", c.name, e.name), func(b *testing.B) {
				for range b.N {
					if !e.fn() {
						b.Fatal("declined")
					}
				}
				b.ReportMetric(float64(b.Elapsed().Nanoseconds())/float64(b.N)/float64(scores), "ns/score")
			})
		}
	}
}
