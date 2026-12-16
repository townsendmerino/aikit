//go:build amd64

package linalg

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// w4a8TileRowsPanelRef is the 4-row-only canonical panel driver that w4a8TileRowsPanel replaced, kept as the
// bit-identity reference for the 8-row driver and as the A B B A harness's base arm. Its panel is
// max(4, (panelBytes/K)&^3) rows.
func w4a8TileRowsPanelRef(aq []int8, aScales []float32, w4 []byte, wScales, dst []float32, M, K, N, group, nGroups, bpr, j0, j1, panelBytes int) int {
	if !cpufeat.HasAVX2 || cpufeat.HasAVX512VNNIVL || M < 4 || group != 32 || K < 32 {
		return 0
	}
	mFull := M &^ 3
	nFull := K / 32
	done := nFull * 32
	var out [4]float32
	wp := w16RowPool.Get().(*[]int16)
	if cap(*wp) < nFull*32 {
		*wp = make([]int16, nFull*32)
	}
	w16 := (*wp)[:nFull*32]
	defer w16RowPool.Put(wp)
	mb := max(4, (panelBytes/K)&^3)
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, mFull)
		for j := j0; j < j1; j++ {
			prow := w4[j*bpr : j*bpr+bpr]
			srow := wScales[j*nGroups : j*nGroups+nGroups]
			unpackW4A8RowI16AVX2(&prow[0], &w16[0], nFull)
			for i := i0; i < i1; i += 4 {
				dotW4A8Tile4RowW16AVX2(&aq[i*K], K, &w16[0], &srow[0], &out[0], nFull)
				for m := range 4 {
					aScale := aScales[i+m]
					if aScale == 0 {
						dst[(i+m)*N+j] = 0
						continue
					}
					total := out[m]
					if done < K {
						// The ragged final group, mopped up exactly as dotW4A8 does
						// it after the AVX2 kernel — same nibble extraction, same
						// scales[nFull], added to the kernel's total in the same
						// place, so a K%32!=0 shape stays bit-identical too.
						arow := aq[(i+m)*K : (i+m)*K+K]
						var acc int32
						for k := done; k < K; k++ {
							b := prow[k>>1]
							nib := b & 0x0F
							if k&1 == 1 {
								nib = b >> 4
							}
							acc += int32(arow[k]) * int32(int(nib)-8)
						}
						total += float32(acc) * srow[nFull]
					}
					dst[(i+m)*N+j] = total * aScale
				}
			}
		}
	}
	return mFull
}

// w4a8Row4TileRowsPanelRef is the 4-row-only LayoutRow4 panel driver that w4a8Row4TileRowsPanel replaced, kept as
// its bit-identity reference.
func w4a8Row4TileRowsPanelRef(aq []int8, aScales []float32, w4Row4 []byte, s4 []uint16, dst []float32, M, K, N, nGroups, bpr, q0, q1, panelBytes int) int {
	if M < 4 {
		return 0
	}
	mFull := M &^ 3
	wp := w16QuadPool.Get().(*[]int16)
	needW := 4 * nGroups * 32
	if cap(*wp) < needW {
		*wp = make([]int16, needW)
	}
	w16Quad := (*wp)[:needW]
	defer w16QuadPool.Put(wp)

	sp := getScaleBuf(8 * nGroups) // 4*nGroups interleaved widened + 4*nGroups de-interleaved per row
	sbuf := *sp
	sInter := sbuf[:4*nGroups]
	sRows := sbuf[4*nGroups : 8*nGroups]
	defer scaleBufPool.Put(sp)

	var out [4]float32
	mb := max(4, (panelBytes/K)&^3)
	for i0 := 0; i0 < mFull; i0 += mb {
		i1 := min(i0+mb, mFull)
		for q := q0; q < q1; q++ {
			blk := w4Row4[q*4*bpr : q*4*bpr+4*bpr]
			sb := s4[q*4*nGroups : q*4*nGroups+4*nGroups]
			unpackW4A8Row4QuadI16AVX2(&blk[0], &w16Quad[0], nGroups)
			widenF16(sInter, sb)
			for g := range nGroups {
				sRows[0*nGroups+g] = sInter[4*g+0]
				sRows[1*nGroups+g] = sInter[4*g+1]
				sRows[2*nGroups+g] = sInter[4*g+2]
				sRows[3*nGroups+g] = sInter[4*g+3]
			}
			for r := range 4 {
				j := q*4 + r
				w16 := w16Quad[r*nGroups*32 : (r+1)*nGroups*32]
				srow := sRows[r*nGroups : (r+1)*nGroups]
				for i := i0; i < i1; i += 4 {
					dotW4A8Tile4RowW16AVX2(&aq[i*K], K, &w16[0], &srow[0], &out[0], nGroups)
					for m := range 4 {
						aScale := aScales[i+m]
						if aScale == 0 {
							dst[(i+m)*N+j] = 0
							continue
						}
						dst[(i+m)*N+j] = out[m] * aScale
					}
				}
			}
		}
	}
	return mFull
}
