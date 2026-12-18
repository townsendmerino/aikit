package linalg

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

var q8_0Rows = []kernreg.Row{
	{Symbol: "dotQ8_0SDOT", Arch: "arm64", Dispatch: "dotQ8_0", Oracle: "TestQ8_0_kernelMatchesGo"},
	{Symbol: "q8_0Tile4x1SDOT", Arch: "arm64", Dispatch: "q8_0DotSpan", Oracle: "TestQ8_0_matmulBitIdenticalToNaive"},
}
