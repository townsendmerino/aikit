//go:build !amd64 && !arm64

package elem

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

// kernelAdapters is empty where elem has no assembly.
func kernelAdapters() []kernreg.Adapter { return nil }
