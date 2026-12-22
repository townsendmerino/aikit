//go:build amd64

package attn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
)

// TestAcc64Rows_takeTheKernels checks what the multi-row drivers claim: which rows, keys and dims they cover for each row count, that
// every output they claim equals the reference, and that they leave every other output alone. The entry points fall back row by row
// to the same bits, so without this a driver that declined everything would pass every equality test.
func TestAcc64Rows_takeTheKernels(t *testing.T) {
	if !cpufeat.HasAVX2 || !cpufeat.HasF16C {
		t.Skip("needs AVX2 and F16C")
	}
	rng := rand.New(rand.NewPCG(47, 53))
	const n, hd, off, stride = 157, 72, 8, 160
	h, kv := rowsHalves(rng, off+n*stride)
	for _, c := range []struct{ m, rows, keys, dims int }{
		{1, 0, 0, 0}, {2, 2, 144, 64}, {3, 2, 144, 64}, {4, 4, 152, 72}, {5, 4, 152, 72}, {6, 6, 144, 64}, {8, 8, 152, 72}, {13, 12, 152, 72},
	} {
		q, scores := randVec(rng, c.m*hd), randVec(rng, c.m*n)
		wantQK, wantAV := rowsReference(c.m, n, hd, off, stride, q, kv, scores)
		check := func(name string, got, want []float32, width, rows, cols, wantCols int) {
			t.Helper()
			if rows != c.rows || cols != wantCols {
				t.Errorf("%s m=%d: covered %d rows x %d, want %d x %d", name, c.m, rows, cols, c.rows, wantCols)
			}
			for i, v := range got {
				claimed := i/width < rows && i%width < cols
				if claimed && math.Float32bits(v) != math.Float32bits(want[i]) {
					t.Fatalf("%s m=%d: output %d is %v, want %v", name, c.m, i, v, want[i])
				}
				if !claimed && !math.IsNaN(float64(v)) {
					t.Fatalf("%s m=%d: output %d was written (%v) but not claimed", name, c.m, i, v)
				}
			}
		}
		nans := func(n int) []float32 {
			s := make([]float32, n)
			for i := range s {
				s[i] = float32(math.NaN())
			}
			return s
		}
		d := nans(c.m * n)
		rows, keys := qkAcc64Rows(q, kv, d, c.m, hd, n, off, stride)
		check("qk f32", d, wantQK, n, rows, keys, c.keys)
		d = nans(c.m * n)
		rows, keys = qkAcc64Rows(q, h, d, c.m, hd, n, off, stride)
		check("qk f16", d, wantQK, n, rows, keys, c.keys)
		d = nans(c.m * hd)
		rows, dims := avAcc64Rows(scores, kv, d, c.m, n, hd, off, stride)
		check("av f32", d, wantAV, hd, rows, dims, c.dims)
		d = nans(c.m * hd)
		rows, dims = avAcc64Rows(scores, h, d, c.m, n, hd, off, stride)
		check("av f16", d, wantAV, hd, rows, dims, c.dims)
	}
}

// TestAcc64Rows_declines: shapes the kernels cannot take go back whole to the row-by-row path.
func TestAcc64Rows_declines(t *testing.T) {
	if !cpufeat.HasAVX2 {
		t.Skip("needs AVX2")
	}
	for _, c := range []struct {
		name           string
		m, n, hd       int
		wantQK, wantAV bool
	}{
		{"taken", 4, 16, 64, true, true},
		{"one row", 1, 16, 64, false, false},
		{"no keys", 4, 0, 64, false, false},
		{"fewer keys than a block", 4, 7, 64, false, true},
		{"two rows, fewer keys than a block", 2, 15, 64, false, true},
		{"width not a multiple of four", 4, 16, 66, false, true},
		{"narrower than a block", 4, 16, 4, true, false},
		{"two rows, narrower than a block", 2, 16, 8, true, false},
		{"wider than the query scratch", 4, 16, 260, false, true},
	} {
		kv := make([]float32, max(1, c.n)*c.hd)
		rows, _ := qkAcc64Rows(make([]float32, c.m*c.hd), kv, make([]float32, c.m*c.n), c.m, c.hd, c.n, 0, c.hd)
		if got := rows != 0; got != c.wantQK {
			t.Errorf("%s: QK taken = %v, want %v", c.name, got, c.wantQK)
		}
		rows, _ = avAcc64Rows(make([]float32, c.m*c.n), kv, make([]float32, c.m*c.hd), c.m, c.n, c.hd, 0, c.hd)
		if got := rows != 0; got != c.wantAV {
			t.Errorf("%s: AV taken = %v, want %v", c.name, got, c.wantAV)
		}
	}
}
