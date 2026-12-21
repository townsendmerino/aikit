//go:build !arm64 && !amd64

package linalg

// NOTE: matmulBTW4A8Into is NOT defined here. amd64 has its own split-half-aware version
// (weightmat_splithalf_amd64.go); every other non-arm64 target gets the canonical one
// (weightmat_canonical_other.go). Splitting it this way keeps the row4 no-ops below shared.

// RepackInt4Row4 is a no-op on non-arm64: the split-half + 4-row-interleave
// layout and its kernel (docs/task-w4a8-neon-bandwidth.md) are arm64/NEON
// only. Always returns false; w is never modified.
func (w *WeightMat) RepackInt4Row4() bool { return false }

// row4Usable is always false on non-arm64 — the split-half + 4-row kernel is
// NEON-only. See the arm64 file's comment for why WrapInt4 needs this.
func row4Usable() bool { return false }

func w4a8BatchCorr(_ *Workspace, _ []int8, _, _, _, _ int, _ []w4a8Op) []int32 { return nil }

// w4a8BatchRow4Span is unreachable off arm64: matmulBTW4A8Batch only calls it
// behind row4Usable(), which is a constant false here. It exists to satisfy the
// portable batch span's reference to the row4 kernel. Panicking rather than
// silently computing nothing means a future caller that reaches it past the
// gate finds out immediately.
func w4a8BatchRow4Span(_ []int8, _ []int32, _ float32, _ []byte, _, _ []float32, _, _, _, _ int) {
	panic("linalg: w4a8BatchRow4Span reached off arm64 — row4Usable() should have gated this")
}

// w4a8BatchRow4SpanF16 is unreachable off arm64, like its f32 twin above.
func w4a8BatchRow4SpanF16(_ []int8, _ []int32, _ float32, _ []byte, _ []uint16, _ []float32, _, _, _, _ int) {
	panic("linalg: w4a8BatchRow4SpanF16 reached off arm64 — row4Usable() should have gated this")
}

func w4a8BatchRow4TileSpan(_ []int8, _ []float32, _ []byte, _, _ []float32, _, _, _, _, _, _, _ int) {
	panic("linalg: w4a8BatchRow4TileSpan reached off arm64 — row4Usable() should have gated this")
}

func w4a8BatchRow4TileSpanF16(_ []int8, _ []float32, _ []byte, _ []uint16, _ []float32, _, _, _, _, _, _, _ int) {
	panic("linalg: w4a8BatchRow4TileSpanF16 reached off arm64 — row4Usable() should have gated this")
}

// repackInt4Row4InPlace is always ok=false off arm64 (int4Row4Usable is false there): input untouched.
func repackInt4Row4InPlace(q4 []byte, q4s []uint16, rows, cols, group int) (WeightMat, bool) {
	return WeightMat{}, false
}
