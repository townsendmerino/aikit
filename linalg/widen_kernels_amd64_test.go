package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/kernreg"
)

func widenAdapters() []kernreg.Adapter {
	return []kernreg.Adapter{
		widenAdapter("cvtBF16ToF32x8AVX2", func() bool { return cpufeat.HasAVX2 }, cvtBF16ToF32x8AVX2),
	}
}
