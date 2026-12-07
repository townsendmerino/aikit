// Package safetensors implements pure-Go safetensors container reading (single
// and sharded, heap and zero-copy mmap) with typed tensor accessors.
package safetensors

import (
	"errors"
	"fmt"
)

// ErrFormat is returned (wrapped) by OpenSafetensors* when the input is not a
// valid safetensors blob (truncated or malformed header, invalid shard index).
var ErrFormat = errors.New("safetensors: malformed or unsupported file format")

func errFormatf(format string, args ...any) error {
	return fmt.Errorf(format+": %w", append(args, ErrFormat)...)
}
