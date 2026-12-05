package linalg

import (
	"fmt"
	"testing"
)

// TestMatmul_zeroDims: the shape checks accept M, K, N >= 0, so an empty batch (M=0), an empty weight (N=0) and K=0 are
// valid calls. Every entry must return without a panic, and at K=0 write the empty product, dst all zero, over a dirty
// dst. Threshold 0 forces the parallel fan-out, where a panic inside a worker is unrecoverable and kills the process:
// before the row4 gate declined cols=0, the arm64 row4 kernels did exactly that at K=0. The grouped-activation batch
// entry quantizes through QuantizeActQ, which refused K=0 outright.
func TestMatmul_zeroDims(t *testing.T) {
	for _, sh := range [][3]int{{0, 64, 8}, {4, 64, 0}, {0, 64, 0}, {1, 0, 8}, {4, 0, 8}, {5, 0, 4}, {0, 0, 0}} {
		M, K, N := sh[0], sh[1], sh[2]
		a := make([]float32, M*K)
		for i := range a {
			a[i] = float32(i%7) - 3
		}
		f32 := make([]float32, N*K)
		i8 := make([]int8, N*K)
		sc := make([]float32, N)
		nG, bpr := groupsFor(K, 32)
		p, s16 := make([]byte, N*bpr), make([]uint16, N*nG)
		for _, g := range []int{0, 32} {
			for _, thr := range []int{1 << 30, 0} {
				mk := func() *Workspace {
					ws := new(Workspace)
					ws.SetActQuantGroup(g)
					ws.SetThreshold(thr)
					return ws
				}
				tag := fmt.Sprintf("M=%d K=%d N=%d actGroup=%d thr=%d", M, K, N, g, thr)
				run := func(name string, f func(dst []float32)) {
					dst := make([]float32, M*N)
					for i := range dst {
						dst[i] = 7
					}
					defer func() {
						if e := recover(); e != nil {
							t.Errorf("%s %s: panic: %v", name, tag, e)
						}
					}()
					f(dst)
					if K == 0 {
						for i, v := range dst {
							if v != 0 {
								t.Errorf("%s %s: dst[%d] = %v, want 0 (the empty product)", name, tag, i, v)
								break
							}
						}
					}
				}
				run("f32", func(d []float32) { w := WrapF32(f32, N, K); w.MatmulBTInto(mk(), a, d, M) })
				run("MatmulBTInto", func(d []float32) { MatmulBTInto(d, a, f32, M, K, N) })
				run("MatmulBTAcc64", func(d []float32) { MatmulBTAcc64(a, f32, d, M, K, N) })
				run("int8/Q8", func(d []float32) { w := WrapInt8(i8, sc, N, K, false); w.MatmulBTInto(mk(), a, d, M) })
				run("int8/W8A8", func(d []float32) { w := WrapInt8(i8, sc, N, K, true); w.MatmulBTInto(mk(), a, d, M) })
				run("int8/W8A8 batch", func(d []float32) {
					w := WrapInt8(i8, sc, N, K, true)
					MatmulBTBatchInto(mk(), a, M, []BatchOp{{W: &w, Dst: d}})
				})
				run("int4 canonical", func(d []float32) {
					w, _ := WrapInt4(p, s16, N, K, 32, LayoutCanonical)
					w.MatmulBTInto(mk(), a, d, M)
				})
				run("int4 canonical W4A8", func(d []float32) {
					w, _ := WrapInt4(p, s16, N, K, 32, LayoutCanonical)
					w.MatmulBTW4A8Into(mk(), a, d, M)
				})
				run("int4 canonical batch", func(d []float32) {
					w, _ := WrapInt4(p, s16, N, K, 32, LayoutCanonical)
					MatmulBTBatchInto(mk(), a, M, []BatchOp{{W: &w, Dst: d}})
				})
				run("int4 canonical Pre", func(d []float32) {
					w, _ := WrapInt4(p, s16, N, K, 32, LayoutCanonical)
					ws := mk()
					var q ActQ
					w.QuantizeActW4A8(ws, a, M, &q)
					w.MatmulBTW4A8PreInto(ws, &q, d, M)
				})
				run("int4 row4-only", func(d []float32) {
					w, ok := WrapInt4(p, s16, N, K, 32, LayoutRow4)
					if !ok { // declined, as int4Row4Usable must for K = 0: nothing ran, so stand in the empty product
						for i := range d {
							d[i] = 0
						}
						return
					}
					w.MatmulBTInto(mk(), a, d, M)
					MatmulBTBatchInto(mk(), a, M, []BatchOp{{W: &w, Dst: d}})
				})
				run("int4 repacked", func(d []float32) {
					w, _ := WrapInt4(p, s16, N, K, 32, LayoutCanonical)
					w.RepackInt4Row4()
					w.RepackInt4SplitHalf()
					w.MatmulBTW4A8Into(mk(), a, d, M)
					MatmulBTBatchInto(mk(), a, M, []BatchOp{{W: &w, Dst: d}})
				})
				run("bf16", func(d []float32) { w := WrapBF16(make([]uint16, N*K), N, K); w.MatmulBTInto(mk(), a, d, M) })
			}
		}
	}
}

// TestInt4Row4Usable_declinesZeroCols: the row4 gate refuses cols = 0 on every core, so neither WrapInt4(LayoutRow4) nor
// RepackInt4Row4 hands an empty weight to a row4 kernel, and PreferredInt4Layout reports canonical for it.
func TestInt4Row4Usable_declinesZeroCols(t *testing.T) {
	if int4Row4Usable(8, 0, 32) {
		t.Error("int4Row4Usable(8, 0, 32) = true, want false")
	}
	if _, ok := WrapInt4([]byte{}, []uint16{}, 8, 0, 32, LayoutRow4); ok {
		t.Error("WrapInt4(LayoutRow4) accepted cols = 0")
	}
	w, _ := WrapInt4([]byte{}, []uint16{}, 8, 0, 32, LayoutCanonical)
	if w.RepackInt4Row4() {
		t.Error("RepackInt4Row4 accepted cols = 0")
	}
	if l := PreferredInt4Layout(8, 0, 32); l == LayoutRow4 {
		t.Error("PreferredInt4Layout(8, 0, 32) = LayoutRow4")
	}
}

// TestQuantizeActQ_zeroK: K = 0 is a valid, empty activation: no panic, an empty block of the requested shape. A negative
// dim still panics.
func TestQuantizeActQ_zeroK(t *testing.T) {
	for _, g := range []int{0, 32} {
		var q ActQ
		QuantizeActQ(nil, 3, 0, g, &q)
		if q.M != 3 || q.K != 0 || q.Group != g || len(q.Q) != 0 {
			t.Errorf("group=%d: ActQ = {M:%d K:%d Group:%d len(Q):%d}, want {3 0 %d 0}", g, q.M, q.K, q.Group, len(q.Q), g)
		}
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("QuantizeActQ with K = -1 did not panic")
			}
		}()
		var q ActQ
		QuantizeActQ(nil, 1, -1, 0, &q)
	}()
}
