//go:build amd64

package linalg

import (
	"github.com/townsendmerino/aikit/v2/internal/cpufeat"
	"github.com/townsendmerino/aikit/v2/internal/ggmltab"
)

//go:noescape
func dotLanes8AVX2(w, a *float32, n int) float32

//go:noescape
func dotIQ2SAVX2(raw *byte, a *float32, nblk int, grid *int8) float32

//go:noescape
func dotIQ2XXSAVX2(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32

//go:noescape
func dotIQ2XSAVX2(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32

//go:noescape
func dotIQ1SAVX2(raw *byte, a *float32, nblk int, grid *int8) float32

//go:noescape
func dotIQ1MAVX2(raw *byte, a *float32, nblk int, grid *int8) float32

//go:noescape
func dotIQ3XXSAVX2(raw *byte, a *float32, nblk int, grid *int8, ksigns *byte) float32

//go:noescape
func dotIQ3SAVX2(raw *byte, a *float32, nblk int, grid *int8) float32

//go:noescape
func dotIQ4NLAVX2(raw *byte, a *float32, nblk int, kv *int8) float32

//go:noescape
func dotIQ4XSAVX2(raw *byte, a *float32, nblk int, kv *int8) float32

//go:noescape
func dotNVFP4AVX2(raw *byte, a *float32, nblk int, e2m1 *int8, scaleTab *float32) float32

//go:noescape
func dotMXFP4AVX2(raw *byte, a *float32, nblk int, e2m1 *int8, scaleTab *float32) float32

//go:noescape
func dotQ2_0AVX2(raw *byte, a *float32, nblk int, q2vals *float32) float32

func dotLanes8Arch(w, a []float32) float32 {
	if !cpufeat.HasAVX2 {
		return dotLanes8Scalar(w, a)
	}
	return dotLanes8AVX2(&w[0], &a[0], len(w))
}

func ggmlHasDotSpan(code uint8) bool {
	if !cpufeat.HasAVX2 {
		return false
	}
	switch code {
	case kqNVFP4, kqMXFP4:
		return true
	case kqIQ2S, kqIQ2XXS, kqIQ2XS, kqIQ1S, kqIQ1M, kqIQ3XXS, kqIQ3S, kqIQ4NL, kqIQ4XS, kqQ2_0:
		return cpufeat.HasF16C
	}
	return false
}

func ggmlDotSpan(code uint8, raw []byte, rb int, a, dst []float32, n0, n1 int, s float32) {
	ap := &a[0]
	k := len(a)
	switch code {
	case kqIQ2S:
		nblk, gp := k/256, &ggmltab.IQ2SGrid[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ2SAVX2(&raw[n*rb], ap, nblk, gp) * s
		}
	case kqIQ2XXS:
		nblk, gp, kp := k/256, &ggmltab.IQ2XXSGrid[0], &ggmltab.KSignsIQ2XS[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ2XXSAVX2(&raw[n*rb], ap, nblk, gp, kp) * s
		}
	case kqIQ2XS:
		nblk, gp, kp := k/256, &ggmltab.IQ2XSGrid[0], &ggmltab.KSignsIQ2XS[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ2XSAVX2(&raw[n*rb], ap, nblk, gp, kp) * s
		}
	case kqIQ1S:
		nblk, gp := k/256, &ggmltab.IQ1SGrid[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ1SAVX2(&raw[n*rb], ap, nblk, gp) * s
		}
	case kqIQ1M:
		nblk, gp := k/256, &ggmltab.IQ1SGrid[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ1MAVX2(&raw[n*rb], ap, nblk, gp) * s
		}
	case kqIQ3XXS:
		nblk, gp, kp := k/256, &ggmltab.IQ3XXSGrid[0], &ggmltab.KSignsIQ2XS[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ3XXSAVX2(&raw[n*rb], ap, nblk, gp, kp) * s
		}
	case kqIQ3S:
		nblk, gp := k/256, &ggmltab.IQ3SGrid[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ3SAVX2(&raw[n*rb], ap, nblk, gp) * s
		}
	case kqIQ4NL:
		nblk, kp := k/32, &ggmltab.KValuesIQ4NL[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ4NLAVX2(&raw[n*rb], ap, nblk, kp) * s
		}
	case kqIQ4XS:
		nblk, kp := k/256, &ggmltab.KValuesIQ4NL[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotIQ4XSAVX2(&raw[n*rb], ap, nblk, kp) * s
		}
	case kqNVFP4:
		nblk, ep, sp := k/64, &ggmltab.E2M1Doubled[0], &ggmltab.UE4M3HalfTab[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotNVFP4AVX2(&raw[n*rb], ap, nblk, ep, sp) * s
		}
	case kqMXFP4:
		nblk, ep, sp := k/32, &ggmltab.E2M1Doubled[0], &ggmltab.E8M0HalfTab[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotMXFP4AVX2(&raw[n*rb], ap, nblk, ep, sp) * s
		}
	case kqQ2_0:
		nblk, qp := k/64, &q2_0Values[0]
		for n := n0; n < n1; n++ {
			dst[n] = dotQ2_0AVX2(&raw[n*rb], ap, nblk, qp) * s
		}
	}
}
