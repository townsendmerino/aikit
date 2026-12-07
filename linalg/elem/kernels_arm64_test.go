package elem

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

// kernelAdapters is elem's arm64 over-read adapters.
func kernelAdapters() []kernreg.Adapter { return expAdapters() }
