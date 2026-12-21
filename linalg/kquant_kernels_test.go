package linalg

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

var kquantRows = []kernreg.Row{
	{Symbol: "dotQ4KAVX2", Arch: "amd64", Dispatch: "dotQ4K", Oracle: "TestQ4K_kernelMatchesGo"},
	{Symbol: "dotQ5KAVX2", Arch: "amd64", Dispatch: "dotQ5K", Oracle: "TestQ56K_kernelMatchesGo"},
	{Symbol: "dotQ6KAVX2", Arch: "amd64", Dispatch: "dotQ6K", Oracle: "TestQ56K_kernelMatchesGo"},
	{Symbol: "q4kTile4AVX2", Arch: "amd64", Dispatch: "kqTiledSpan", Oracle: "TestMatmulKQ_amd64TileBitIdentical"},
	{Symbol: "q5kTile4AVX2", Arch: "amd64", Dispatch: "kqTiledSpan", Oracle: "TestMatmulKQ_amd64TileBitIdentical"},
	{Symbol: "q6kTile4AVX2", Arch: "amd64", Dispatch: "kqTiledSpan", Oracle: "TestMatmulKQ_amd64TileBitIdentical"},
	{Symbol: "dotPartials16SDOT", Arch: "arm64", Dispatch: "dotPartials16", Oracle: "TestKQuantDotPartials_matchesScalar"},
	{Symbol: "q4kIntDotsSDOT", Arch: "arm64", Dispatch: "dotQ4K", Oracle: "TestQ4K_arm64BitIdentical"},
	{Symbol: "q4kDot4RowsSDOT", Arch: "arm64", Dispatch: "q4kDot4Cols", Oracle: "TestQ4KDot4Rows_bitIdentical"},
	{Symbol: "q4kRowConstsNEON", Arch: "arm64", Dispatch: "q4kTileSpan", Oracle: "TestQ4KRowConsts_matchesGo"},
	{Symbol: "q4kTile4x2SDOT", Arch: "arm64", Dispatch: "q4kTileSpan", Oracle: "TestQ4KTile_matmulBitIdentical"},
	{Symbol: "q5kIntDotsSDOT", Arch: "arm64", Dispatch: "dotQ5K", Oracle: "TestQ56K_kernelMatchesGo"},
	{Symbol: "q6kIntDotsSDOT", Arch: "arm64", Dispatch: "dotQ6K", Oracle: "TestQ56K_kernelMatchesGo"},
	{Symbol: "q5kDot4RowsSDOT", Arch: "arm64", Dispatch: "q5kDot4Cols", Oracle: "TestQ56KDot4Rows_bitIdentical"},
	{Symbol: "q6kDot4RowsSDOT", Arch: "arm64", Dispatch: "q6kDot4Cols", Oracle: "TestQ56KDot4Rows_bitIdentical"},
	{Symbol: "q5kRowConstsNEON", Arch: "arm64", Dispatch: "q5kTileSpan", Oracle: "TestQ5KRowConsts_matchesGo"},
	{Symbol: "q5kTile4x2SDOT", Arch: "arm64", Dispatch: "q5kTileSpan", Oracle: "TestQ56KTile_matmulBitIdentical"},
	{Symbol: "q6kTile4x2SDOT", Arch: "arm64", Dispatch: "q6kTileSpan", Oracle: "TestQ56KTile_matmulBitIdentical"},
}
