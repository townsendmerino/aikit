package linalg

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

var ggmlnativeRows = []kernreg.Row{
	{Symbol: "dotLanes8AVX2", Arch: "amd64", Dispatch: "dotLanes8Arch", Oracle: "TestGGMLNative_dotLanes8BitIdentical"},
	{Symbol: "dotIQ2SAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ2XXSAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ2XSAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ1SAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ1MAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ3XXSAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ3SAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ4NLAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ4XSAVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotNVFP4AVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotMXFP4AVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotQ2_0AVX2", Arch: "amd64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},

	{Symbol: "dotLanes8NEON", Arch: "arm64", Dispatch: "dotLanes8Arch", Oracle: "TestGGMLNative_dotLanes8BitIdentical"},
	{Symbol: "dotIQ2SNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ2XXSNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ2XSNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ1SNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ1MNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ3XXSNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ3SNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ4NLNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotIQ4XSNEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotNVFP4NEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotMXFP4NEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
	{Symbol: "dotQ2_0NEON", Arch: "arm64", Dispatch: "ggmlDotSpan", Oracle: "TestGGMLNative_simdBitIdenticalRandom"},
}
