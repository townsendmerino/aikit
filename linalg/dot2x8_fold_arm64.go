//go:build arm64

package linalg

// dotNEON2x8Fold adds, for each of `groups` consecutive groups of eight b-rows (bStride BYTES apart), the 16 dots of rows
// a0 and a1 with the group's rows over n floats into dst0 (row a0) and dst1 (row a1), eight floats a group. It reads n
// floats of each row and reads and writes 8*groups floats of each dst.
//
//go:noescape
func dotNEON2x8Fold(a0, a1, b *float32, bStride, n, groups int, dst0, dst1 *float32)

// dot2x8Fold is blockedFill's row-pair step: for each of `groups` groups of eight b-rows starting at b (rows bStride
// floats apart) it adds the dots of a0 and a1 with them, over n floats, into dst0 and dst1.
func dot2x8Fold(a0, a1, b *float32, bStride, n, groups int, dst0, dst1 *float32) {
	dotNEON2x8Fold(a0, a1, b, bStride*4, n, groups, dst0, dst1)
}
