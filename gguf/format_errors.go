// Package gguf implements pure-Go GGUF v2/v3 container reading (single and split shards)
// and K-quant/IQ/MXFP4 dequantization.
package gguf

import (
	"errors"
	"fmt"
)

// ErrFormat is returned (wrapped) by OpenGGUF* when the input is not a valid
// GGUF blob: bad magic, unsupported version, or truncated / malformed header.
var ErrFormat = errors.New("gguf: malformed or unsupported file format")

func errFormatf(format string, args ...any) error {
	return fmt.Errorf(format+": %w", append(args, ErrFormat)...)
}
