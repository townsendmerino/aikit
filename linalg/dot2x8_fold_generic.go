//go:build !arm64

package linalg

import "unsafe"

// dot2x8Fold is the portable form of the arm64 kernel: for each of `groups` groups of eight b-rows starting at b (rows
// bStride floats apart) it adds the dots of a0 and a1 with them, over n floats, into dst0 and dst1. blockedFill reaches
// it only where has2x8Kernel is set, which is arm64; this keeps the symbol defined, and tested, on every arch.
func dot2x8Fold(a0, a1, b *float32, bStride, n, groups int, dst0, dst1 *float32) {
	var s [64]float32
	as := [2][]float32{unsafe.Slice(a0, n), unsafe.Slice(a1, n)}
	ds := [2][]float32{unsafe.Slice(dst0, 8*groups), unsafe.Slice(dst1, 8*groups)}
	for g := range groups {
		row := func(j int) *float32 { return (*float32)(unsafe.Add(unsafe.Pointer(b), (g*8+j)*bStride*4)) }
		Dot2x8(a0, a1, row(0), row(1), row(2), row(3), row(4), row(5), row(6), row(7), n/4, &s)
		for r := range 2 {
			for j := range 8 {
				sum := s[r*32+j*4] + s[r*32+j*4+1] + s[r*32+j*4+2] + s[r*32+j*4+3]
				bj := unsafe.Slice(row(j), n)
				for k := n / 4 * 4; k < n; k++ {
					sum += as[r][k] * bj[k]
				}
				ds[r][g*8+j] += sum
			}
		}
	}
}
