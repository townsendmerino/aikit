//go:build amd64

package linalg

// unpackW4A8RowU8AVX2 writes a canonical int4 weight row's nGroups*32 centred weights to w8 as int8, 32 bytes
// a group, in the lane order dot_w4a8_tile_u8_amd64.s describes, and each group's eight int32 lane corrections
// (128 times the sum of the lane's four weights) to corr. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func unpackW4A8RowU8AVX2(packed *byte, w8 *int8, corr *int32, nGroups int)

// permuteActU8AVX2 rewrites nGroups*32 int8 activations of one row as unsigned bytes (a ^ 0x80, that is a+128)
// in the same lane order. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func permuteActU8AVX2(src *int8, dst *uint8, nGroups int)

// dotW4A8Tile4RowU8AVX2 computes four W4A8 outputs in one call — four rows of permuted activations, actStride
// bytes apart, against one weight row unpacked by unpackW4A8RowU8AVX2 — into dst[0..3], before the activation
// scale. Bit-identical to four calls of dotW4A8FoldAVX2. nGroups is K/32 and a ragged final group is the
// caller's. Only safe when cpufeat.HasAVX2. See dot_w4a8_tile_u8_amd64.s.
//
//go:noescape
func dotW4A8Tile4RowU8AVX2(act *uint8, actStride int, w8 *int8, corr *int32, scales *float32, dst *float32, nGroups int)

// unpackW4A8Row4QuadU8AVX2 unpacks a LayoutRow4 quad (four rows, 64 bytes a group, split-half nibbles) into
// four contiguous rows, each as unpackW4A8RowU8AVX2 writes it: row r's weights at w8[r*nGroups*32:] and its
// lane corrections at corr[r*nGroups*8:]. Only safe when cpufeat.HasAVX2.
//
//go:noescape
func unpackW4A8Row4QuadU8AVX2(packed4 *byte, w8 *int8, corr *int32, nGroups int)
