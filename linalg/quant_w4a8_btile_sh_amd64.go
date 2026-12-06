//go:build amd64

package linalg

// dotW4A8Tile4RowB8Sh4AVX2, Sh2 and Sh1 are dotW4A8Tile4RowB8AVX2 with the pair sums of four, two (rows 1 and 3)
// or one (row 3) of its rows widened by shifts instead of a multiply; same arguments, same bits. Only safe when
// cpufeat.HasAVX2. See dot_w4a8_btile_sh_amd64.s.
//
//go:noescape
func dotW4A8Tile4RowB8Sh4AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)

//go:noescape
func dotW4A8Tile4RowB8Sh2AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)

//go:noescape
func dotW4A8Tile4RowB8Sh1AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)

// w4a8ByteKernel is the four-row kernel w4a8ByteTileRowsPanel calls.
var w4a8ByteKernel = dotW4A8Tile4RowB8AVX2
