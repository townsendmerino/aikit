package linalg

import "github.com/townsendmerino/aikit/v2/internal/kernreg"

// dotmicroRows are the f32 register microkernels with more than one a-row.
var dotmicroRows = []kernreg.Row{
	{Symbol: "dotFMA3x4", Arch: "amd64", Dispatch: "blockRows3x4", Oracle: "TestDot3x4_matchesDotFMA8"},
	{Symbol: "dotFMA3x4Fold", Arch: "amd64", Dispatch: "blockRows3x4", Oracle: "TestDot3x4Fold_matchesDot3x4ThenAdd"},
	{Symbol: "dotNEON2x8", Arch: "arm64", Dispatch: "Dot2x8", Oracle: "TestDot2x8_equalsDot8x4"},
	{Symbol: "dotNEON2x8Fold", Arch: "arm64", Dispatch: "dot2x8Fold", Oracle: "TestDot2x8Fold_matchesDot2x8ThenFold"},
}
