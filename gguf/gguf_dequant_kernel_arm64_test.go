//go:build arm64

package gguf

// dequantKernelsActive reports whether dequantQ4KBlock and dequantQ6KBlock run their vector kernels on this CPU.
func dequantKernelsActive() bool { return true }
