package attn

import (
	"fmt"
	"strings"
	"testing"
)

// TestStridedEntries_spanOverflowPanics: an offset/stride whose span bOff + (N-1)·rowStride + K overflows int must be refused
// by the entry's own "too short" check. With plain int arithmetic (N-1)·2^60 wraps to 0 at N = 17, the check passes with a
// one-row cache, and the kernel is handed the stride: a Go bounds panic on the K%4 != 0 loops, a wild read on the assembly
// path (K%4 == 0, N >= 16).
func TestStridedEntries_spanOverflowPanics(t *testing.T) {
	const N = 17
	const stride = 1 << 60 // (N-1)*stride == 1<<64 == 0 in int
	panicOf := func(fn func()) (out string) {
		defer func() {
			if p := recover(); p != nil {
				out = fmt.Sprint(p)
			}
		}()
		fn()
		return "returned normally"
	}
	for _, K := range []int{3, 4} {
		q := make([]float32, K)
		keys := make([]float32, K) // one row, where 17 rows 2^60 apart were asked for
		dst := make([]float32, N)
		sc := make([]float32, N)
		out := make([]float32, K)
		for name, fn := range map[string]func(){
			"MatmulQKAcc64":      func() { MatmulQKAcc64(q, keys, dst, 1, K, N, 0, stride) },
			"MatmulQKAcc64Group": func() { MatmulQKAcc64Group(q, keys, dst, 1, K, N, 0, stride) },
			"MatmulAVAcc64":      func() { MatmulAVAcc64(sc, keys, out, make([]float64, K), 1, N, K, 0, stride) },
			"MatmulAVAcc64Group": func() { MatmulAVAcc64Group(sc, keys, out, make([]float64, K), 1, N, K, 0, stride) },
		} {
			if got := panicOf(fn); !strings.Contains(got, name+" ") || !strings.Contains(got, "too short") {
				t.Errorf("%s K=%d N=%d rowStride=1<<60, len=%d: want the entry's \"too short\" panic, got: %s", name, K, N, len(keys), got)
			}
		}
	}
}
