package attn

import (
	"math"

	"github.com/townsendmerino/aikit/v2/linalg/elem"
)

// Fused (FlashAttention-style) attention over one query tile, keeping the score block resident.
//
// WHAT THIS IS. The materialized schedule writes a kt x nKeys score block, reads and rewrites it in
// the softmax, and reads it again for scores*V: three trips through memory for a block that is
// megabytes at a production tile budget. This blocks over KEYS instead, keeping the score block
// small enough to stay in cache and folding it into the output accumulator with a running max and a
// running sum, so the kt x nKeys matrix never exists.
//
// IT IS NOT BIT-IDENTICAL TO A MATERIALIZED QK -> SOFTMAX -> AV, and that is structural rather than
// incidental: the running-max rescale re-associates both the softmax denominator and the AV fold.
// Callers that need bit-identity must not use it. AttendTileFused is gated raw-bit against a frozen
// reference of ITSELF (fusedattn_test.go), which is the property that actually travels — "the fused
// schedule computes what it computed yesterday" — and separately against
// MatmulQKAcc64+softmax+MatmulAVAcc64 at a cosine floor, which is a sanity bound and NOT a bit gate.
//
// THE f64 math.Exp IS PART OF THE BITS, NOT AN OVERSIGHT. Both exponentials below widen to float64,
// call math.Exp, and narrow back. Replacing them with a float32 exp (linalg.ExpF32) changes results
// and is a numerics decision for the caller, not a cleanup — do not "fix" it here.
//
// THE SCORE BLOCK IS ROW-TILED HERE, NOT BY THE CALLER. A tile of any height is folded fusedRowTile
// rows at a time, so the score block is fusedRowTile x FusedAttnKeyBlock floats whatever kt is, and
// it stays in L1 beside the Q rows and the K column tile the matmul is reading. Each row's result is
// its own: the matmuls are M-invariant (the contract mm carries, below) and every other step is
// row-wise, so the split is invisible in the bits (TestAttendTileFused_rowSplitInvariant).
//
// A KEY BLOCK IS TRIMMED TO THE KEYS ITS ROWS CAN SEE. Past the widest upper bound of the rows being
// folded every score is masked, so the block's width is cut to that bound rounded up to
// fusedKeyAlign. The kept keys' scores and the kept terms of the AV fold are computed as the full
// block computes them, and a dropped term is a zero score times a finite V, which adds nothing: the
// bits are unchanged for finite K and V (TestAttendTileFused_bitIdenticalToGoinferRef runs tiles that
// end mid-prefix against the untrimmed reference). A causal tile pays for the keys below its last
// row and not for the rest of the block. The trim needs FusedAttnScratch.VPart; a scratch without
// it computes every block at full width, to the same bits.
//
// SCRATCH IS EXPLICIT (FusedAttnScratch), never pooled internally and never grown here: a caller
// running one of these per worker needs to own the lifetime, and a hidden pool would either allocate
// per call or serialise them. The kernel allocates nothing. See NewFusedAttnScratch / Fits for the
// reuse contract.
//
// Provenance: moved from goinfer decoder/fusedattn.go (P19), body verbatim.
// See docs/task-goinfer-kernel-moves.md M1.

// FusedAttnKeyBlock is the key-block width. 256 and 512 measured within noise of each other and
// both beat 1024; 512 keeps the per-tile score block at kt*512 floats, which is the point — small
// enough to stay resident, which is the entire mechanism.
const FusedAttnKeyBlock = 512

// fusedRowTile is how many query rows are folded at a time. 32 rows of FusedAttnKeyBlock scores are
// 64 KiB: with the Q rows and one K column tile beside them that is inside a 128 KiB L1, and it is
// MatmulBT's own row block, so one fold is one pass of its column tiles.
const fusedRowTile = 32

// fusedKeyAlign is the multiple a trimmed key block's width is rounded up to. It has to be a
// multiple of the column group and of the lane count of every kernel mm may run, so a kept column
// stays in the vector body it was in and a kept term stays in its lane: 8 covers the NEON and AVX2
// MatmulBT kernels, 16 leaves room for a 16-lane one.
const fusedKeyAlign = 16

// FusedAttnTrimMin is the least a trim must remove from a key block to be taken. A trimmed block's V
// rows are copied next to each other (FusedAttnScratch.VPart); below this the copy costs what the
// narrower matmuls save.
//
// So a fold is trimmed only when at least FusedAttnTrimMin keys lie past the widest upper bound of
// its rows. A caller whose rows all see to within FusedAttnTrimMin keys of the last key (decode's
// one row; a causal sweep of no more than FusedAttnTrimMin rows, however it is cut into tiles) never
// has a block trimmed, and can build its scratch without VPart for the same speed
// (TestAttendTileFused_noTrimNearTheLastKey).
const FusedAttnTrimMin = 64

// FusedAttnScratch holds the per-worker buffers AttendTileFused needs. Every buffer is used as a
// PREFIX slice, so a larger one is always acceptable — that is what lets a pool slot be reused
// across shapes rather than reallocated per call.
//
// VPart holds a trimmed key block's V rows, hd*FusedAttnKeyBlock floats at most. It is optional: a
// scratch built without it (a struct literal of the other five) still fits, and its key blocks are
// then not trimmed, which costs time on a causal tile and changes no output. Where no block can be
// trimmed (FusedAttnTrimMin) it is never read, and leaving it out saves its memory for nothing lost.
type FusedAttnScratch struct {
	SBlk, Tmp, Acc, MRun, LRun []float32
	VPart                      []float32
}

// NewFusedAttnScratch allocates scratch for a tile of kt query rows and head dim hd. The buffers are
// sized by the rows folded at a time, not by kt, so a tall tile costs no more than a short one.
func NewFusedAttnScratch(kt, hd int) *FusedAttnScratch {
	rt := min(kt, fusedRowTile)
	return &FusedAttnScratch{
		SBlk:  make([]float32, rt*FusedAttnKeyBlock),
		Tmp:   make([]float32, rt*hd),
		Acc:   make([]float32, rt*hd),
		MRun:  make([]float32, rt),
		LRun:  make([]float32, rt),
		VPart: make([]float32, hd*FusedAttnKeyBlock),
	}
}

// FusedAttnScratchLen is how many float32s NewFusedAttnScratch(kt, hd) allocates, for a caller that budgets its scratch.
func FusedAttnScratchLen(kt, hd int) int {
	rt := min(kt, fusedRowTile)
	return rt*FusedAttnKeyBlock + 2*rt*hd + 2*rt + hd*FusedAttnKeyBlock
}

// Fits reports whether this scratch is already large enough for a tile of kt rows and head dim hd, so a caller can keep
// one per worker and replace it only when a shape outgrows it. A nil scratch fits nothing. VPart is not required (see
// FusedAttnScratch); CanTrim reports whether it is large enough.
func (f *FusedAttnScratch) Fits(kt, hd int) bool {
	rt := min(kt, fusedRowTile)
	return f != nil &&
		len(f.SBlk) >= rt*FusedAttnKeyBlock &&
		len(f.Tmp) >= rt*hd && len(f.Acc) >= rt*hd &&
		len(f.MRun) >= rt && len(f.LRun) >= rt
}

// CanTrim reports whether VPart holds a trimmed key block's V rows at head dim hd, which is what lets a causal tile skip
// the keys past its last row.
func (f *FusedAttnScratch) CanTrim(hd int) bool {
	return f != nil && len(f.VPart) >= hd*FusedAttnKeyBlock
}

// fusedOpts are attendTileFused's settings. The exported entries pass the production values; the
// tests vary them to show the gates see a wrong one.
type fusedOpts struct {
	contractExp bool
	rowTile     int // query rows folded at a time
	keyAlign    int // a trimmed key block's width is a multiple of this
	trimMin     int // the least a trim must remove to be taken
}

func fusedDefaults(contractExp bool) fusedOpts {
	return fusedOpts{contractExp: contractExp, rowTile: fusedRowTile, keyAlign: fusedKeyAlign, trimMin: FusedAttnTrimMin}
}

// AttendTileFused computes one query tile's attention into ch, keeping the score block resident.
// It returns false when it declines, in which case the caller must run a materialized path instead.
//
//	mm    matmul callback, (a, b, dst, M, K, N) — linalg.MatmulBT satisfies it. It must OVERWRITE dst (see the output contract below)
//	      and be M- and N-invariant as MatmulBT is: an output depends on its own a-row and b-row only, whatever M is and wherever
//	      the row sits, and for N or K a multiple of fusedKeyAlign it is the value a wider call gives the same column or the same
//	      leading terms. The row tiling and the key-block trim rest on it
//	qh    gathered Q for this tile, [kt, hd]
//	kh    gathered K, [nKeys, hd]
//	vBlk  gathered V in BLOCK-MAJOR layout — see GatherVBlockMajor
//	ch    output, [kt, hd]
//	lo/hi per-row INCLUSIVE key bounds, already mapped to physical columns
//
// lo/hi express a contiguous per-row key range. A predicate mask that is not contiguous (tree
// attention, for one) cannot be folded into a key-blocked running softmax this way; such callers
// must use a materialized path.
//
// Output contract: overwrites ch; do not pre-zero. The mm callback must itself OVERWRITE its dst, not accumulate into it: mm is handed sc's scratch
// (SBlk, then Tmp), which still holds the previous key block's scores and is never zeroed between blocks, so a callback that adds into dst, or
// assumes it starts at zero, is wrong from the second block on. linalg.MatmulBT qualifies (it zeroes internally). sc's buffers are scratch: their
// contents on entry are ignored.
func AttendTileFused(
	mm func(a, b, dst []float32, M, K, N int),
	qh, kh, vBlk, ch []float32,
	sc *FusedAttnScratch,
	kt, hd, nKeys int, scale float64,
	lo, hi []int,
) bool {
	return attendTileFused(mm, qh, kh, vBlk, ch, sc, kt, hd, nKeys, scale, lo, hi, fusedDefaults(false))
}

// AttendTileFusedContractExp is AttendTileFused with the score exponential taken
// from the S-06 contract kernel (vectorised NEON/AVX2) instead of f64 math.Exp,
// and the per-element score scale applied in float32 instead of widening to f64.
//
// FOR CALLERS WHOSE GATE IS COSINE, NOT BITS. AttendTileFused's f64 math.Exp is
// part of its bit contract and goinfer's raw-bit gate depends on it — that entry
// is unchanged and must stay so. The vision towers gate at cosine >= 0.9999 and
// do not need those bits: before P6a they ran the f32 expF32Core through
// SoftmaxRowScaledInto and passed the same gates, so this restores the exp KIND
// item 13 chose for them while keeping P6a's fused schedule (audit M-09).
//
// Why it matters: math.Exp is ~2.7x (M1) / ~3.1x (3700X) an expF32Core and
// 12-28x a contract exp, and a ViT runs one per score element — 7.25 G per
// so400m image at np=4096. The closed form softmax/attention-matmul =
// t_exp/(2*hd*t_mac) puts the f64 exp at ~2-3x the QK^T+AV MACs it sits between,
// i.e. the exponential costs more than the attention it is part of.
//
// The running-max correction stays f64 math.Exp deliberately: it is evaluated
// once per (row, key block) rather than per element, so it is free, and it
// multiplies the whole accumulator — the one place in this kernel where the
// extra accuracy is worth having.
//
// NOT bit-identical to AttendTileFused, by construction and by intent.
//
// Output contract: overwrites ch; do not pre-zero. The mm callback must itself OVERWRITE its dst, not accumulate into it: mm is handed sc's scratch
// (SBlk, then Tmp), which still holds the previous key block's scores and is never zeroed between blocks, so a callback that adds into dst, or
// assumes it starts at zero, is wrong from the second block on. linalg.MatmulBT qualifies (it zeroes internally). sc's buffers are scratch: their
// contents on entry are ignored.
func AttendTileFusedContractExp(
	mm func(a, b, dst []float32, M, K, N int),
	qh, kh, vBlk, ch []float32,
	sc *FusedAttnScratch,
	kt, hd, nKeys int, scale float64,
	lo, hi []int,
) bool {
	return attendTileFused(mm, qh, kh, vBlk, ch, sc, kt, hd, nKeys, scale, lo, hi, fusedDefaults(true))
}

// attendTileFused folds kt rows o.rowTile at a time (attendRows). Rows are independent, so the split
// changes no output.
func attendTileFused(
	mm func(a, b, dst []float32, M, K, N int),
	qh, kh, vBlk, ch []float32,
	sc *FusedAttnScratch,
	kt, hd, nKeys int, scale float64,
	lo, hi []int,
	o fusedOpts,
) bool {
	if mm == nil || !sc.Fits(kt, hd) {
		return false
	}
	for r0 := 0; r0 < kt; r0 += o.rowTile {
		r1 := min(r0+o.rowTile, kt)
		attendRows(mm, qh[r0*hd:r1*hd], kh, vBlk, ch[r0*hd:r1*hd], sc, r1-r0, hd, nKeys, scale, lo[r0:r1], hi[r0:r1], o)
	}
	return true
}

// attendRows is one fold: kt rows (at most o.rowTile) against every key block any of them reads.
func attendRows(
	mm func(a, b, dst []float32, M, K, N int),
	qh, kh, vBlk, ch []float32,
	sc *FusedAttnScratch,
	kt, hd, nKeys int, scale float64,
	lo, hi []int,
	o fusedOpts,
) {
	scale32 := float32(scale)
	sBlk, tmp, acc, mRun, lRun := sc.SBlk, sc.Tmp, sc.Acc, sc.MRun, sc.LRun
	for i := range kt {
		mRun[i], lRun[i] = float32(math.Inf(-1)), 0
	}
	clear(acc[:kt*hd])
	// The widest bound any row in this fold needs: past it every row is masked, so the whole
	// remaining key range is skippable. This is the block-skip that causality buys, and it is worth
	// nothing on the LAST rows of a prompt and a great deal on the first.
	hiMax := -1
	loMin := nKeys
	for i := range kt {
		if hi[i] > hiMax {
			hiMax = hi[i]
		}
		if lo[i] < loMin {
			loMin = lo[i]
		}
	}
	for k0 := 0; k0 < nKeys; k0 += FusedAttnKeyBlock {
		if k0 > hiMax {
			break
		}
		k1 := min(k0+FusedAttnKeyBlock, nKeys)
		nFull := k1 - k0
		// A block entirely below every row's window start contributes nothing — every row's
		// [lo,hi] fails to overlap it, so the per-row a0>a1 branch below would zero it and
		// continue without touching acc/mRun/lRun. Skipping the two matmuls changes nothing about
		// the result; it just stops paying for output every row already discards.
		if k1-1 < loMin {
			continue
		}
		// The trim: only the block holding hiMax can be cut, and only its tail. n is the width both
		// matmuls and the softmax see; the V operand is the block's rows cut to n, copied into VPart
		// when the scratch has one.
		n := nFull
		vOp := vBlk[k0*hd : k0*hd+hd*nFull]
		if w := (hiMax - k0 + o.keyAlign) / o.keyAlign * o.keyAlign; nFull-w >= o.trimMin && len(sc.VPart) >= hd*w {
			n = w
			vOp = sc.vPart(vOp, hd, nFull, n)
		}
		mm(qh, kh[k0*hd:(k0+n)*hd], sBlk[:kt*n], kt, hd, n)
		for i := range kt {
			row := sBlk[i*n : i*n+n]
			a0, a1 := max(lo[i], k0), min(hi[i], k0+n-1) // this row's allowed sub-range in the block
			if a0 > a1 {
				clear(row)
				continue
			}
			j0, j1 := a0-k0, a1-k0
			blkMax := float32(math.Inf(-1))
			if o.contractExp {
				// f32 scale — the f64 widen per score element is the pass dead-ends
				// §4.4 / item 13 removed from the towers and P6a reintroduced.
				for j := j0; j <= j1; j++ {
					row[j] *= scale32
					if row[j] > blkMax {
						blkMax = row[j]
					}
				}
			} else {
				blkMax = scaleMaxAcc64(row[j0:j1+1], scale)
			}
			mNew := mRun[i]
			if blkMax > mNew {
				mNew = blkMax
			}
			corr := float32(math.Exp(float64(mRun[i] - mNew)))
			var sum float64
			clear(row[:j0])
			// Subtract in float32 first, for both exponentials: SoftmaxExpAcc64 then sees
			// float64(row[j]-mNew) bit-for-bit, matching the scalar loop while replaying math.Exp
			// four lanes at once.
			seg := row[j0 : j1+1]
			subF32(seg, mNew)
			if o.contractExp {
				// Batched through the contract kernel rather than element-by-element:
				// that is what reaches the NEON/AVX2 exp at all.
				elem.ExpContractInto(seg, seg)
				for _, e := range seg {
					sum += float64(e)
				}
			} else {
				sum = SoftmaxExpAcc64(seg, 0)
			}
			clear(row[j1+1 : n])
			lRun[i] = lRun[i]*corr + float32(sum)
			mRun[i] = mNew
			if corr != 1 {
				av := acc[i*hd : (i+1)*hd]
				for d := range av {
					av[d] *= corr
				}
			}
		}
		mm(sBlk[:kt*n], vOp, tmp[:kt*hd], kt, n, hd)
		for i := range kt * hd {
			acc[i] += tmp[i]
		}
	}
	for i := range kt {
		av := acc[i*hd : (i+1)*hd]
		out := ch[i*hd : i*hd+hd]
		if lRun[i] == 0 { // no key in range — leave the row zero, as a masked path does
			clear(out)
			continue
		}
		inv := 1 / lRun[i]
		for d := range av {
			out[d] = av[d] * inv
		}
	}
}

// vPart copies the first n columns of a block-major V block ([hd, nFull], rows nFull apart) into
// f.VPart as [hd, n], the contiguous operand mm needs for a trimmed block. The caller has checked
// that VPart holds hd*n.
func (f *FusedAttnScratch) vPart(vBlock []float32, hd, nFull, n int) []float32 {
	vp := f.VPart[:hd*n]
	for d := range hd {
		copy(vp[d*n:d*n+n], vBlock[d*nFull:d*nFull+n])
	}
	return vp
}

// GatherVBlockMajor writes one kv head's V in the BLOCK-MAJOR layout AttendTileFused requires:
// block b occupies [b*FusedAttnKeyBlock*hd, ...) holding [hd, n] contiguously, which is what the mm
// callback's b operand needs for the per-block AV fold.
//
// A materialized path wants [hd, nKeys], and a key-range slice of THAT is not contiguous — which is
// why the layout is chosen at gather time rather than re-transposed per block. Same work, different
// order: the gather is not made more expensive by this, only differently indexed.
//
// It also gathers this head's K into kh as [nKeys, hd]. vals/keys are the caller's cache, strided by
// kvDim with this head at offset kvh*hd.
//
// Output contract: overwrites kh and vBlk; do not pre-zero. Both are fully rewritten from keys and vals.
func GatherVBlockMajor(kh, vBlk, keys, vals []float32, kvh, hd, kvDim, nKeys int) {
	for s := range nKeys {
		kvBase := s*kvDim + kvh*hd
		copy(kh[s*hd:s*hd+hd], keys[kvBase:kvBase+hd])
		b0 := (s / FusedAttnKeyBlock) * FusedAttnKeyBlock
		n := min(FusedAttnKeyBlock, nKeys-b0)
		vrow := vals[kvBase : kvBase+hd]
		for d := range hd {
			vBlk[b0*hd+d*n+(s-b0)] = vrow[d]
		}
	}
}
