package linalg

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

var q8_0Rows = []kernreg.Row{
	{Symbol: "dotQ8_0AVX2", Arch: "amd64", Dispatch: "dotQ8_0", Oracle: "TestQ8_0_kernelMatchesGo"},
	{Symbol: "q8_0Cols4AVX2", Arch: "amd64", Dispatch: "q8_0DotSpan", Oracle: "TestQ8_0_matmulBitIdenticalToNaive"},
	{Symbol: "q8_0Tile4AVX2", Arch: "amd64", Dispatch: "q8_0DotSpan", Oracle: "TestQ8_0_matmulBitIdenticalToNaive"},
	{Symbol: "dotQ8_0SDOT", Arch: "arm64", Dispatch: "dotQ8_0", Oracle: "TestQ8_0_kernelMatchesGo"},
	{Symbol: "q8_0Tile4x1SDOT", Arch: "arm64", Dispatch: "q8_0DotSpan", Oracle: "TestQ8_0_matmulBitIdenticalToNaive"},
}

// q8_0FiniteRow is seqI8's pattern as nG Q8_0 blocks whose f16 scale d is finite.
func q8_0FiniteRow(nG int) []byte {
	row := make([]byte, nG*q8_0BlockBytes)
	for i, c := range seqI8(len(row), 1) {
		row[i] = byte(c)
	}
	for g := range nG {
		row[g*q8_0BlockBytes+1] &^= 0x40
	}
	return row
}
