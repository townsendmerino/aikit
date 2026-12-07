//go:build arm64 || amd64

package linalg

import (
	"fmt"

	"github.com/townsendmerino/aikit/v2/linalg/internal/shape"
)

// repackInt4Row4Quad writes ONE quad's worth of canonical int4 nibbles (src,
// 4*K/2 bytes: row 0..3) into split-half + 4-row-interleaved order in dst
// (64 bytes per 32-weight group: 16B row0, 16B row1, 16B row2, 16B row3).
// dst and src must not overlap.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:4*K/2].
func repackInt4Row4Quad(dst, src []byte, K int) {
	if K%32 != 0 {
		panic(fmt.Sprintf("linalg: RepackInt4Row4Quad requires K a multiple of 32, got %d", K))
	}
	bpr := K / 2
	shape.RequireLen("repackInt4Row4Quad", "dst", len(dst), 4*bpr)
	shape.RequireLen("repackInt4Row4Quad", "src", len(src), 4*bpr)
	nGroups := K / 32
	r0 := src[0*bpr : 1*bpr]
	r1 := src[1*bpr : 2*bpr]
	r2 := src[2*bpr : 3*bpr]
	r3 := src[3*bpr : 4*bpr]
	for g := range nGroups {
		gb := g * 16
		obase := g * 64
		repackSplitHalfGroup(dst[obase:obase+16], r0[gb:gb+16])
		repackSplitHalfGroup(dst[obase+16:obase+32], r1[gb:gb+16])
		repackSplitHalfGroup(dst[obase+32:obase+48], r2[gb:gb+16])
		repackSplitHalfGroup(dst[obase+48:obase+64], r3[gb:gb+16])
	}
}

// repackInt4Row4ScalesQuad interleaves one quad's per-group f32 scales: src is
// 4*nGroups floats (row0..row3), dst has group g's 4 scales at dst[4*g:4*g+4].
// dst and src must not overlap.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:4*nGroups].
func repackInt4Row4ScalesQuad(dst, src []float32, nGroups int) {
	shape.RequireLen("repackInt4Row4ScalesQuad", "dst", len(dst), 4*nGroups)
	shape.RequireLen("repackInt4Row4ScalesQuad", "src", len(src), 4*nGroups)
	for g := range nGroups {
		for r := range 4 {
			dst[4*g+r] = src[r*nGroups+g]
		}
	}
}
