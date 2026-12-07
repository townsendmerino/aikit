//go:build amd64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

func f16FusedKernelActive() bool {
	return cpufeat.HasAVX2 && cpufeat.HasF16C && !cpufeat.HasAVX512VNNIVL
}

// layoutRefF32 is the f32-scale reference for a repacked WeightMat's own layout (split-half here), following
// the amd64 WeightMat.MatmulBTW4A8Into dispatch; nil when wm has no repacked layout.
func layoutRefF32(ws *Workspace, a []float32, wm *WeightMat, q4 []byte, s32 []float32, M, K, N int) []float32 {
	if wm.q4Row4 != nil {
		out := make([]float32, M*N)
		if g := wm.groupFor(ws); g > 0 {
			matmulW4A8Grouped(ws, g, a, int4Layout{r4: wm.q4Row4, r4S: repackW4A8Row4Scales(s32, N, K, 32), group: 32, K: K}, out, M, N)
			return out
		}
		matmulBTW4A8Into(ws, a, q4, s32, out, M, K, N, 32)
		return out
	}
	if wm.q4SplitHalf == nil {
		return nil
	}
	out := make([]float32, M*N)
	if g := wm.groupFor(ws); g > 0 {
		matmulW4A8Grouped(ws, g, a, int4Layout{w4: q4, sh: wm.q4SplitHalf, wS: s32, group: 32, K: K}, out, M, N)
		return out
	}
	if M == 1 {
		matmulBTW4A8SplitHalfInto(ws, a, wm.q4SplitHalf, s32, out, K, N, 32)
	} else {
		matmulBTW4A8SplitHalfMultiInto(ws, a, wm.q4SplitHalf, s32, out, M, K, N, 32)
	}
	return out
}

// batchRow4RefF32 is matmulBTW4A8Batch over the same row4 op with f32 interleaved scales.
func batchRow4RefF32(ws *Workspace, a []float32, q4 []byte, s32 []float32, wm *WeightMat, M, K, N int) []float32 {
	out := make([]float32, M*N)
	matmulBTW4A8Batch(ws, a, M, K, 32, []w4a8Op{{W4: q4, Scales: s32, Row4: wm.q4Row4, Row4Scales: repackW4A8Row4Scales(s32, N, K, 32), Dst: out, N: N}})
	return out
}
