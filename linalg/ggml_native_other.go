//go:build !amd64 && !arm64

package linalg

func ggmlHasDotSpan(code uint8) bool { return false }

func ggmlDotSpan(code uint8, raw []byte, rb int, a, dst []float32, n0, n1 int, s float32) {}

func dotLanes8Arch(w, a []float32) float32 { return dotLanes8Scalar(w, a) }
