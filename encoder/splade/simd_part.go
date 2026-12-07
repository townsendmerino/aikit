//go:build goexperiment.simd

package splade

import "simd"

const maxF32Lanes = 16

func loadF32Part(s []float32) simd.Float32s {
	var probe simd.Float32s
	var buf [maxF32Lanes]float32
	copy(buf[:], s)
	return simd.LoadFloat32s(buf[:probe.Len()])
}

func storeF32Part(v simd.Float32s, s []float32) {
	var buf [maxF32Lanes]float32
	v.Store(buf[:v.Len()])
	copy(s, buf[:])
}
