package encoder

import "testing"

// TestEmbed_emptyIDsZeroUnderEveryPooling: BERT.Embed and GTE.Embed on an empty id slice return the D-length zero
// vector (poolOne's degenerate case) under CLS pooling as under mean pooling. The CLS path runs the last layer for row
// 0 only, and an empty sequence has no row 0.
func TestEmbed_emptyIDsZeroUnderEveryPooling(t *testing.T) {
	check := func(name string, D int, embed func() []float32) {
		t.Helper()
		var v []float32
		mustNotPanic(t, name, func() { v = embed() })
		if len(v) != D {
			t.Errorf("%s: len %d, want %d", name, len(v), D)
		}
		for i, x := range v {
			if x != 0 {
				t.Errorf("%s: v[%d] = %v, want the zero vector", name, i, x)
				break
			}
		}
	}
	for _, pool := range []pooling{poolMean, poolCLS} {
		b := synthBERT(1)
		b.pool = pool
		check("BERT.Embed(empty) pool="+string(pool), b.cfg.Hidden, func() []float32 { return b.Embed([]int32{}) })
		g := synthGTE(1)
		g.pool = pool
		check("GTE.Embed(empty) pool="+string(pool), g.cfg.Hidden, func() []float32 { return g.Embed(nil) })
	}
}
