package linalg

import (
	"fmt"
	"strings"
	"testing"
)

// TestMatmulBTAcc64Strided_spanOverflowPanics: a b view whose largest index bOff + (N-1)·bRowStride + (K-1)·bElemStride
// overflows int must be refused as out of range, not wrap to a small index that passes the bounds check.
func TestMatmulBTAcc64Strided_spanOverflowPanics(t *testing.T) {
	const K, N = 5, 17 // (N-1)·2^60 and (K-1)·2^62 both wrap to 0
	for _, c := range []struct{ rowStride, elemStride int }{{1 << 60, 1}, {1, 1 << 62}} {
		got := func() (out string) {
			defer func() {
				if p := recover(); p != nil {
					out = fmt.Sprint(p)
				}
			}()
			MatmulBTAcc64Strided(make([]float32, K), make([]float32, 64), make([]float32, N), 1, K, N, 0, c.rowStride, c.elemStride)
			return "returned normally"
		}()
		if !strings.Contains(got, "strided b out of range") {
			t.Errorf("rowStride=%d elemStride=%d: want the \"strided b out of range\" panic, got: %s", c.rowStride, c.elemStride, got)
		}
	}
}
