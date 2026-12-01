//go:build amd64

package attn

// SKETCH (KS2 mechanisms B and C, branch ks-attn-qktranspose; not wired into any dispatch).

// qkAcc64AVX16T is qkAcc64AVX16 with each row read four dims at a time and transposed in registers; qw is q widened to f64.
//
//go:noescape
func qkAcc64AVX16T(qw *float64, rows *float32, rowStrideBytes int, k4 int, n16 int, dst *float32)

// qkAcc64AVX16TP is qkAcc64AVX16T with one software prefetch per row per cache line; K must be a multiple of 16 (k16 = K/16).
//
//go:noescape
func qkAcc64AVX16TP(qw *float64, rows *float32, rowStrideBytes int, k16 int, n16 int, dst *float32)
