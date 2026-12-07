package gguf

import "github.com/townsendmerino/aikit/v2/internal/ggmltab"

// The IQ* dequant codebooks and the shared sign table live in internal/ggmltab, which linalg's native GGUF kinds read
// too, and which pins them to ggml's source. These names alias them (slices: the same backing arrays).
var (
	iq2xxsGrid  = ggmltab.IQ2XXSGrid
	iq2xsGrid   = ggmltab.IQ2XSGrid
	iq2sGrid    = ggmltab.IQ2SGrid
	iq3xxsGrid  = ggmltab.IQ3XXSGrid
	iq3sGrid    = ggmltab.IQ3SGrid
	iq1sGrid    = ggmltab.IQ1SGrid
	ksignsIQ2XS = ggmltab.KSignsIQ2XS
)
