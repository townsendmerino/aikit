//go:build !arm64 && !amd64

package attn

// scaleMaxBlocks has no vector port on this arch: scaleMaxAcc64's loop takes every value.
func scaleMaxBlocks(seg []float32, scale float64) (done int, m float32) { return 0, negInf32 }

// subBlocks has no vector port on this arch: subF32's loop takes every value.
func subBlocks(seg []float32, m float32) (done int) { return 0 }
