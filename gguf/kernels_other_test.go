//go:build !amd64 && !arm64

package gguf

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

// kernelAdapters is empty where embed has no assembly.
func kernelAdapters() []kernreg.Adapter { return nil }
