//go:build amd64

package linalg

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// tile8RealDir names a directory holding one real int4 projection per file (gate.bin, down.bin): five
// little-endian int64s (rows, cols, group, len(q4), len(scales)), the canonical packed nibbles, then the
// binary16 group scales. The real-matrix test and benchmark skip when it is unset.
var tile8RealDir = flag.String("tile8.realdir", "", "directory of real int4 projections for the 8-row tile arm")

type tile8Mat struct {
	name    string
	q4      []byte
	scales  []float32
	N, K    int
	nGroups int
	bpr     int
}

func loadTile8Mat(tb testing.TB, name string) tile8Mat {
	tb.Helper()
	b, err := os.ReadFile(filepath.Join(*tile8RealDir, name+".bin"))
	if err != nil {
		tb.Fatal(err)
	}
	var h [5]int64
	for i := range h {
		h[i] = int64(binary.LittleEndian.Uint64(b[8*i:]))
	}
	rows, cols, group, nq, ns := int(h[0]), int(h[1]), int(h[2]), int(h[3]), int(h[4])
	if group != 32 {
		tb.Fatalf("%s: group %d, want 32", name, group)
	}
	q4 := b[40 : 40+nq]
	s16 := make([]uint16, ns)
	for i := range s16 {
		s16[i] = binary.LittleEndian.Uint16(b[40+nq+2*i:])
	}
	scales := make([]float32, ns)
	widenF16(scales, s16)
	nGroups, bpr := groupsFor(cols, group)
	if nq != rows*bpr || ns != rows*nGroups {
		tb.Fatalf("%s: %d bytes / %d scales for %dx%d", name, nq, ns, rows, cols)
	}
	return tile8Mat{name: name, q4: q4, scales: scales, N: rows, K: cols, nGroups: nGroups, bpr: bpr}
}

func randomTile8Mat(r *rand.Rand, N, K int) tile8Mat {
	w := make([]float32, N*K)
	for i := range w {
		w[i] = float32(r.NormFloat64())
	}
	q4, s := QuantizeGroupsInt4(w, N, K, 32)
	nGroups, bpr := groupsFor(K, 32)
	return tile8Mat{name: fmt.Sprintf("rand%dx%d", N, K), q4: q4, scales: s, N: N, K: K, nGroups: nGroups, bpr: bpr}
}

// tile8Acts returns M quantized activation rows of width K, with row zeroRow's scale forced to zero
// (pass -1 for none) so the zero-scale branch is covered.
func tile8Acts(r *rand.Rand, M, K, zeroRow int) ([]int8, []float32) {
	a := make([]float32, M*K)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	aq := make([]int8, M*K)
	as := make([]float32, M)
	quantizeRowsInto(aq, as, a, M, K, 1)
	if zeroRow >= 0 {
		as[zeroRow] = 0
	}
	return aq, as
}

// tile8Run fills dst's first M&^3 rows over all N columns, split over workers column spans the way
// matmulBTW4A8Into splits them: rows == 4 is the replaced 4-row driver (w4a8TileRowsPanelRef) on its own panel,
// rows == -4 is that driver on w4a8PanelRows' panel (the panel change alone), and rows == 8 is the production
// w4a8TileRowsPanel.
func tile8Run(m tile8Mat, aq []int8, as []float32, dst []float32, M, workers, rows int) {
	span := func(j0, j1 int) {
		switch rows {
		case 8:
			w4a8TileRowsPanel(aq, as, m.q4, m.scales, dst, M, m.K, m.N, 32, m.nGroups, m.bpr, j0, j1, w4a8TilePanelBytes)
		case -4:
			w4a8TileRowsPanelRef(aq, as, m.q4, m.scales, dst, M, m.K, m.N, 32, m.nGroups, m.bpr, j0, j1, w4a8PanelRows(w4a8TilePanelBytes, m.K)*m.K)
		default:
			w4a8TileRowsPanelRef(aq, as, m.q4, m.scales, dst, M, m.K, m.N, 32, m.nGroups, m.bpr, j0, j1, w4a8TilePanelBytes)
		}
	}
	if workers <= 1 {
		span(0, m.N)
		return
	}
	parallelSpawnCols(m.N, workers, span)
}

func tile8Skip(tb testing.TB) {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL {
		tb.Skip("the AVX2 tiles run only on an AVX2 core without AVX-512 VNNI")
	}
}

// TestDotW4A8Tile8RowW16_bitIdenticalToTile4 asserts dotW4A8Tile8RowW16AVX2 equals two
// dotW4A8Tile4RowW16AVX2 calls bit for bit across group counts, full-range activations and a padded row
// stride, and that perturbing one row's activation moves that row's output and no other.
func TestDotW4A8Tile8RowW16_bitIdenticalToTile4(t *testing.T) {
	tile8Skip(t)
	r := rand.New(rand.NewPCG(3, 5))
	for _, nG := range []int{1, 2, 3, 7, 48, 280, 301} {
		K := nG * 32
		stride := K + 32
		act := make([]int8, 8*stride)
		for i := range act {
			act[i] = int8(r.IntN(256) - 128)
		}
		packed := make([]byte, K/2)
		for i := range packed {
			packed[i] = byte(r.IntN(256))
		}
		scales := make([]float32, nG)
		for i := range scales {
			scales[i] = float32(r.NormFloat64()) * 0.01
		}
		w16 := make([]int16, K)
		unpackW4A8RowI16AVX2(&packed[0], &w16[0], nG)
		var want, got [8]float32
		dotW4A8Tile4RowW16AVX2(&act[0], stride, &w16[0], &scales[0], &want[0], nG)
		dotW4A8Tile4RowW16AVX2(&act[4*stride], stride, &w16[0], &scales[0], &want[4], nG)
		dotW4A8Tile8RowW16AVX2(&act[0], stride, &w16[0], &scales[0], &got[0], nG)
		for m := range 8 {
			if math.Float32bits(got[m]) != math.Float32bits(want[m]) {
				t.Fatalf("nGroups=%d row %d: 8-row tile %v (%#08x), 4-row tile %v (%#08x)", nG, m, got[m], math.Float32bits(got[m]), want[m], math.Float32bits(want[m]))
			}
		}
		// break-it-first: each row reads its own activations and writes its own lane.
		for m := range 8 {
			act[m*stride+5] ^= 0x41
			var moved [8]float32
			dotW4A8Tile8RowW16AVX2(&act[0], stride, &w16[0], &scales[0], &moved[0], nG)
			act[m*stride+5] ^= 0x41
			for k := range 8 {
				same := math.Float32bits(moved[k]) == math.Float32bits(got[k])
				if k == m && same && w16[5] != 0 {
					t.Fatalf("nGroups=%d: perturbing row %d did not move its output", nG, m)
				}
				if k != m && !same {
					t.Fatalf("nGroups=%d: perturbing row %d moved row %d", nG, m, k)
				}
			}
		}
	}
}

// tile8Compare runs both panel drivers over m at each M and worker count and asserts every output is
// bit-identical, with one zero-scale row in each activation block.
func tile8Compare(t *testing.T, m tile8Mat, Ms []int, workers []int) {
	r := rand.New(rand.NewPCG(uint64(m.K), uint64(m.N)))
	for _, M := range Ms {
		aq, as := tile8Acts(r, M, m.K, M/2+1)
		for _, w := range workers {
			want := make([]float32, M*m.N)
			got := make([]float32, M*m.N)
			for i := range got {
				got[i] = float32(math.NaN())
				want[i] = float32(math.NaN())
			}
			tile8Run(m, aq, as, want, M, w, 4)
			for _, rows := range []int{8, -4} {
				tile8Run(m, aq, as, got, M, w, rows)
				for i := range want {
					if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
						t.Fatalf("%s M=%d w=%d: out[%d,%d] arm %d %v, 4-row %v", m.name, M, w, i/m.N, i%m.N, rows, got[i], want[i])
					}
				}
			}
		}
	}
}

// TestW4A8TileRowsPanel_tile8BitIdenticalRandom covers the production driver and the replaced one on the new
// panel against the replaced driver on random weights, including a K whose panel row count differs between them.
func TestW4A8TileRowsPanel_tile8BitIdenticalRandom(t *testing.T) {
	tile8Skip(t)
	r := rand.New(rand.NewPCG(9, 13))
	for _, sh := range [][2]int{{40, 96}, {37, 1536}, {64, 8960}} {
		tile8Compare(t, randomTile8Mat(r, sh[0], sh[1]), []int{8, 32, 48}, []int{1, 3})
	}
}

// TestW4A8TileRowsPanel_tile8BitIdenticalReal is the same comparison on the real projections in -tile8.realdir,
// at M values with and without a 4-row tail.
func TestW4A8TileRowsPanel_tile8BitIdenticalReal(t *testing.T) {
	tile8Skip(t)
	if *tile8RealDir == "" {
		t.Skip("-tile8.realdir not set")
	}
	for _, name := range []string{"gate", "down"} {
		tile8Compare(t, loadTile8Mat(t, name), []int{32, 36, 509, 512}, []int{1, 8, 16})
	}
}

// BenchmarkW4A8Tile8AB times the tile alone (activations quantized once, outside the loop) on a real
// projection from -tile8.realdir, with tile8Run's three arms: tile4 (the replaced driver), tile4m (the replaced
// driver on the new panel) and tile8 (the production driver).
func BenchmarkW4A8Tile8AB(b *testing.B) {
	tile8Skip(b)
	if *tile8RealDir == "" {
		b.Skip("-tile8.realdir not set")
	}
	for _, name := range []string{"gate", "down"} {
		m := loadTile8Mat(b, name)
		for _, M := range []int{32, 512} {
			aq, as := tile8Acts(rand.New(rand.NewPCG(1, uint64(M))), M, m.K, -1)
			dst := make([]float32, M*m.N)
			for _, w := range []int{1, 8} {
				for _, rows := range []int{4, 8, -4} {
					arm := fmt.Sprintf("tile%d", rows)
					if rows < 0 {
						arm = "tile4m"
					}
					b.Run(fmt.Sprintf("%s/M%d/w%d/%s", name, M, w, arm), func(b *testing.B) {
						for b.Loop() {
							tile8Run(m, aq, as, dst, M, w, rows)
						}
						macs := float64(M) * float64(m.K) * float64(m.N)
						b.ReportMetric(macs/(float64(b.Elapsed().Nanoseconds())/float64(b.N)), "GMAC/s")
					})
				}
			}
		}
	}
}
