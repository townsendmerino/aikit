package gguf

import (
	"slices"

	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

// kernelAdapters gathers the arm64 over-read adapters each kernel family declares
// beside its own test file.
func kernelAdapters() []kernreg.Adapter {
	return slices.Concat(
		ggufDequantAdapters(),
	)
}
