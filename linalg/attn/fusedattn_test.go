package attn

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// refAttendTileFused is goinfer's decoder/fusedattn.go body, FROZEN at the move (M1). It is the
// thing AttendTileFused must reproduce bit-for-bit; it is deliberately a copy rather than a call,
// because a reference that shares code with the thing it checks proves nothing.
func refAttendTileFused(
	mm func(a, b, dst []float32, M, K, N int),
	qh, kh, vBlk, ch []float32,
	sBlk, tmp, acc, mRun, lRun []float32,
	kt, hd, nKeys int, scale float64,
	lo, hi []int,
) bool {
	for i := range kt {
		mRun[i], lRun[i] = float32(math.Inf(-1)), 0
	}
	for i := range kt * hd {
		acc[i] = 0
	}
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
	for k0 := 0; k0 < nKeys; k0 += 512 {
		if k0 > hiMax {
			break
		}
		k1 := min(k0+512, nKeys)
		n := k1 - k0
		if k1-1 < loMin {
			continue
		}
		mm(qh, kh[k0*hd:k1*hd], sBlk[:kt*n], kt, hd, n)
		for i := range kt {
			row := sBlk[i*n : i*n+n]
			a0, a1 := max(lo[i], k0), min(hi[i], k1-1)
			if a0 > a1 {
				for j := range row {
					row[j] = 0
				}
				continue
			}
			j0, j1 := a0-k0, a1-k0
			blkMax := float32(math.Inf(-1))
			for j := j0; j <= j1; j++ {
				row[j] = float32(float64(row[j]) * scale)
				if row[j] > blkMax {
					blkMax = row[j]
				}
			}
			mNew := mRun[i]
			if blkMax > mNew {
				mNew = blkMax
			}
			corr := float32(math.Exp(float64(mRun[i] - mNew)))
			var sum float64
			for j := range j0 {
				row[j] = 0
			}
			for j := j0; j <= j1; j++ {
				e := math.Exp(float64(row[j] - mNew))
				row[j] = float32(e)
				sum += e
			}
			for j := j1 + 1; j < n; j++ {
				row[j] = 0
			}
			lRun[i] = lRun[i]*corr + float32(sum)
			mRun[i] = mNew
			if corr != 1 {
				av := acc[i*hd : (i+1)*hd]
				for d := range av {
					av[d] *= corr
				}
			}
		}
		mm(sBlk[:kt*n], vBlk[k0*hd:k0*hd+hd*n], tmp[:kt*hd], kt, n, hd)
		for i := range kt * hd {
			acc[i] += tmp[i]
		}
	}
	for i := range kt {
		av := acc[i*hd : (i+1)*hd]
		o := ch[i*hd : i*hd+hd]
		if lRun[i] == 0 {
			for d := range o {
				o[d] = 0
			}
			continue
		}
		inv := 1 / lRun[i]
		for d := range av {
			o[d] = av[d] * inv
		}
	}
	return true
}

// refGatherKVFused is goinfer's gatherKVFused, frozen at the move.
func refGatherKVFused(kh, vBlk, keys, vals []float32, kvh, hd, kvDim, nKeys int) {
	for s := range nKeys {
		kvBase := s*kvDim + kvh*hd
		copy(kh[s*hd:s*hd+hd], keys[kvBase:kvBase+hd])
		b0 := (s / 512) * 512
		n := min(512, nKeys-b0)
		vrow := vals[kvBase : kvBase+hd]
		for d := range hd {
			vBlk[b0*hd+d*n+(s-b0)] = vrow[d]
		}
	}
}

// fusedCase is one (shape, data) configuration the gate drives both implementations with.
type fusedCase struct {
	name          string
	kt, hd, nKeys int
	kvh, kvDim    int
	scale         float64
	window        int // 0 = causal to the row; >0 = sliding window
	fill          func(r *rand.Rand, i int) float32
	tail          int // keys after the tile's last row: 0 puts the tile at the end of the prefix
}

// bounds is the case's per-row key range: row i sits at position nKeys-tail-kt+i (clamped to 0) and reads keys up to
// itself, from the window's start when there is one.
func (c fusedCase) bounds() (lo, hi []int) {
	lo = make([]int, c.kt)
	hi = make([]int, c.kt)
	for i := range c.kt {
		pos := max(c.nKeys-c.tail-c.kt+i, 0)
		hi[i] = pos
		if c.window > 0 && pos-c.window+1 > 0 {
			lo[i] = pos - c.window + 1
		}
	}
	return lo, hi
}

// fusedGateCases spans the shapes goinfer actually calls with AND the ones that break a key-blocked
// schedule: nKeys either side of the 512 block boundary, tails at K%4 / K%8 / K%32, and head dims
// 64/128/256. A kernel that is right at nKeys=1024 and wrong at 1025 is the failure this catches.
func fusedGateCases() []fusedCase {
	wide := func(r *rand.Rand, i int) float32 {
		// wide binades: values spanning ~2^-60..2^60 so the running max actually moves and the
		// rescale path (corr != 1) is exercised rather than skipped.
		return float32(math.Ldexp(r.Float64()*2-1, r.Intn(121)-60))
	}
	small := func(r *rand.Rand, i int) float32 { return float32(r.NormFloat64()) * 0.1 }
	denorm := func(r *rand.Rand, i int) float32 {
		if i%7 == 0 {
			return float32(math.Ldexp(1, -140)) // denormal
		}
		return float32(r.NormFloat64())
	}
	var cs []fusedCase
	for _, hd := range []int{64, 128, 256} {
		for _, nk := range []int{1, 7, 33, 64, 511, 512, 513, 1024, 1025, 1536} {
			cs = append(cs,
				fusedCase{"causal/wide", 8, hd, nk, 1, 2 * hd, 1 / math.Sqrt(float64(hd)), 0, wide, 0},
				fusedCase{"causal/small", 8, hd, nk, 0, hd, 1 / math.Sqrt(float64(hd)), 0, small, 0},
			)
			if nk > 64 {
				cs = append(cs, fusedCase{"window/denorm", 8, hd, nk, 1, 2 * hd, 0.125, 48, denorm, 0})
			}
		}
	}
	// Row tiling and key-block trimming: tiles shorter than, equal to and taller than fusedRowTile, odd heights, and tiles that
	// end mid-prefix, so the last key block their rows read is cut (a tail of 150 trims it; a tail of 9 leaves less than
	// FusedAttnTrimMin to cut and the block stays whole). Head dims with a 4- and a 2-remainder take MatmulBT's k and column tails.
	// One data fill a case, in rotation: the frozen reference is a scalar loop, and the full cross product costs minutes
	// under the race detector for no shape it does not already have.
	tiled := []func(kt, hd, nKeys, tail int) fusedCase{
		func(kt, hd, nKeys, tail int) fusedCase {
			return fusedCase{"tiled/wide", kt, hd, nKeys, 1, 2 * hd, 1 / math.Sqrt(float64(hd)), 0, wide, tail}
		},
		func(kt, hd, nKeys, tail int) fusedCase {
			return fusedCase{"tiled/small", kt, hd, nKeys, 0, hd, 1 / math.Sqrt(float64(hd)), 0, small, tail}
		},
		func(kt, hd, nKeys, tail int) fusedCase {
			return fusedCase{"tiled/window", kt, hd, nKeys, 1, 2 * hd, 0.125, 300, denorm, tail}
		},
	}
	n := 0
	for _, s := range []struct {
		hd  int
		kts []int
	}{
		{60, []int{1, 3, 33}},
		{64, []int{1, 2, 3, 31, 32, 33, 100}},
		{66, []int{2, 33, 100}},
		{96, []int{33}},
		{128, []int{32, 33}},
	} {
		for _, kt := range s.kts {
			for _, g := range []struct{ nKeys, tail int }{{700, 0}, {700, 150}, {530, 500}, {1300, 513}, {1300, 9}, {2100, 1000}} {
				cs = append(cs, tiled[n%len(tiled)](kt, s.hd, g.nKeys, g.tail))
				n++
			}
		}
	}
	return cs
}

// fusedInputs is one case's operands: the gathered K and block-major V, the tile's Q and its per-row bounds.
type fusedInputs struct {
	qh, kh, vBlk []float32
	lo, hi       []int
}

func (c fusedCase) inputs() fusedInputs {
	r := rand.New(rand.NewSource(int64(c.kt*1_000_003 + c.hd*10_007 + c.nKeys)))
	keys := make([]float32, c.nKeys*c.kvDim)
	vals := make([]float32, c.nKeys*c.kvDim)
	for i := range keys {
		keys[i] = c.fill(r, i)
		vals[i] = c.fill(r, i+1)
	}
	in := fusedInputs{qh: make([]float32, c.kt*c.hd), kh: make([]float32, c.nKeys*c.hd), vBlk: make([]float32, c.hd*c.nKeys)}
	for i := range in.qh {
		in.qh[i] = c.fill(r, i+2)
	}
	in.lo, in.hi = c.bounds()
	GatherVBlockMajor(in.kh, in.vBlk, keys, vals, c.kvh, c.hd, c.kvDim, c.nKeys)
	return in
}

// reference runs the frozen body on the case, with the full-height scratch it was written for.
func (c fusedCase) reference(in fusedInputs) []float32 {
	ch := make([]float32, c.kt*c.hd)
	refAttendTileFused(linalg.MatmulBT, in.qh, in.kh, in.vBlk, ch,
		make([]float32, c.kt*512), make([]float32, c.kt*c.hd), make([]float32, c.kt*c.hd),
		make([]float32, c.kt), make([]float32, c.kt),
		c.kt, c.hd, c.nKeys, c.scale, in.lo, in.hi)
	return ch
}

// firstBitDiff is the index of the first element whose bits differ, or -1.
func firstBitDiff(a, b []float32) int {
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i
		}
	}
	return -1
}

// TestAttendTileFused_bitIdenticalToGoinferRef is M1's gate: RAW BITS against the frozen goinfer
// body, never a tolerance. The fused schedule re-associates a softmax denominator, so a tolerance
// test would pass on a genuinely different schedule — the whole point of the move is that goinfer's
// long-prompt goldens, already regenerated once for P19, must not move again.
func TestAttendTileFused_bitIdenticalToGoinferRef(t *testing.T) {
	for _, c := range fusedGateCases() {
		r := rand.New(rand.NewSource(int64(c.kt*1_000_003 + c.hd*10_007 + c.nKeys)))
		keys := make([]float32, c.nKeys*c.kvDim)
		vals := make([]float32, c.nKeys*c.kvDim)
		for i := range keys {
			keys[i] = c.fill(r, i)
			vals[i] = c.fill(r, i+1)
		}
		qh := make([]float32, c.kt*c.hd)
		for i := range qh {
			qh[i] = c.fill(r, i+2)
		}
		lo, hi := c.bounds()

		khA := make([]float32, c.nKeys*c.hd)
		vBlkA := make([]float32, c.hd*c.nKeys)
		khB := make([]float32, c.nKeys*c.hd)
		vBlkB := make([]float32, c.hd*c.nKeys)
		refGatherKVFused(khA, vBlkA, keys, vals, c.kvh, c.hd, c.kvDim, c.nKeys)
		GatherVBlockMajor(khB, vBlkB, keys, vals, c.kvh, c.hd, c.kvDim, c.nKeys)
		for i := range khA {
			if math.Float32bits(khA[i]) != math.Float32bits(khB[i]) {
				t.Fatalf("%s hd=%d nKeys=%d: gather kh[%d] %08x != %08x",
					c.name, c.hd, c.nKeys, i, math.Float32bits(khA[i]), math.Float32bits(khB[i]))
			}
		}
		for i := range vBlkA {
			if math.Float32bits(vBlkA[i]) != math.Float32bits(vBlkB[i]) {
				t.Fatalf("%s hd=%d nKeys=%d: gather vBlk[%d] %08x != %08x",
					c.name, c.hd, c.nKeys, i, math.Float32bits(vBlkA[i]), math.Float32bits(vBlkB[i]))
			}
		}

		chA := make([]float32, c.kt*c.hd)
		chB := make([]float32, c.kt*c.hd)
		refAttendTileFused(linalg.MatmulBT, qh, khA, vBlkA, chA,
			make([]float32, c.kt*512), make([]float32, c.kt*c.hd), make([]float32, c.kt*c.hd),
			make([]float32, c.kt), make([]float32, c.kt),
			c.kt, c.hd, c.nKeys, c.scale, lo, hi)
		sc := NewFusedAttnScratch(c.kt, c.hd)
		if !AttendTileFused(linalg.MatmulBT, qh, khB, vBlkB, chB, sc, c.kt, c.hd, c.nKeys, c.scale, lo, hi) {
			t.Fatalf("%s hd=%d nKeys=%d: AttendTileFused declined a shape the reference accepted",
				c.name, c.hd, c.nKeys)
		}
		for i := range chA {
			if math.Float32bits(chA[i]) != math.Float32bits(chB[i]) {
				t.Fatalf("%s hd=%d nKeys=%d: ch[%d] ref %08x (%v) != aikit %08x (%v)",
					c.name, c.hd, c.nKeys, i, math.Float32bits(chA[i]), chA[i],
					math.Float32bits(chB[i]), chB[i])
			}
		}
	}
}

// TestFusedAttnScratch_sizedByTheRowTile holds the scratch's size contract: NewFusedAttnScratch allocates what
// FusedAttnScratchLen says, that is enough for any tile height (it is sized by the rows folded at a time), and a tile
// taller than fusedRowTile costs no more scratch than one of fusedRowTile rows.
func TestFusedAttnScratch_sizedByTheRowTile(t *testing.T) {
	for _, hd := range []int{1, 60, 64, 128} {
		for _, kt := range []int{1, 2, fusedRowTile - 1, fusedRowTile, fusedRowTile + 1, 537, 4096} {
			f := NewFusedAttnScratch(kt, hd)
			if got, want := len(f.SBlk)+len(f.Tmp)+len(f.Acc)+len(f.MRun)+len(f.LRun)+len(f.VPart), FusedAttnScratchLen(kt, hd); got != want {
				t.Errorf("kt=%d hd=%d: NewFusedAttnScratch holds %d floats, FusedAttnScratchLen says %d", kt, hd, got, want)
			}
			if !f.Fits(kt, hd) || !f.Fits(1, hd) {
				t.Errorf("kt=%d hd=%d: a fresh scratch does not fit its own shape", kt, hd)
			}
			if kt >= fusedRowTile {
				if !f.Fits(1<<20, hd) {
					t.Errorf("kt=%d hd=%d: a scratch for a full row tile must fit any taller tile", kt, hd)
				}
				if FusedAttnScratchLen(kt, hd) != FusedAttnScratchLen(fusedRowTile, hd) {
					t.Errorf("kt=%d hd=%d: scratch grows past the row tile", kt, hd)
				}
			} else if f.Fits(kt+1, hd) {
				t.Errorf("kt=%d hd=%d: a scratch for %d rows claims to fit %d", kt, hd, kt, kt+1)
			}
			if f.Fits(kt, hd+1) {
				t.Errorf("kt=%d hd=%d: a scratch claims to fit a wider head", kt, hd)
			}
		}
	}
	if (*FusedAttnScratch)(nil).Fits(1, 1) || (*FusedAttnScratch)(nil).CanTrim(1) {
		t.Error("a nil scratch fits a shape")
	}
	f := NewFusedAttnScratch(64, 64)
	if !f.CanTrim(64) || f.CanTrim(65) {
		t.Errorf("a fresh scratch for hd=64: CanTrim(64)=%t CanTrim(65)=%t, want true and false", f.CanTrim(64), f.CanTrim(65))
	}
	f.VPart = nil
	if !f.Fits(64, 64) || f.CanTrim(64) {
		t.Errorf("a scratch without VPart: Fits=%t CanTrim=%t, want true and false", f.Fits(64, 64), f.CanTrim(64))
	}
}

// countingMM is the matmul a head worker hands the tile (a Workspace that never fans out) behind a count of the outputs
// it was asked for. It allocates nothing, so it serves both the allocation check and the trim check below.
type countingMM struct {
	ws      linalg.Workspace
	outputs int
}

func newCountingMM() *countingMM {
	c := &countingMM{}
	c.ws.SetThreshold(1 << 62)
	return c
}

func (c *countingMM) mm(a, b, dst []float32, M, K, N int) {
	c.outputs += M * N
	c.ws.MatmulBT(a, b, dst, M, K, N)
}

// TestAttendTileFused_trimNeedsVPartAndNeverAllocates holds the scratch contract's two halves. A scratch without VPart
// is accepted and gives the bits a scratch with one gives, by computing its key blocks at full width: the matmul is
// asked for more outputs. And the kernel allocates nothing either way, so a caller that builds the scratch as a struct
// literal on every call pays no garbage for it.
func TestAttendTileFused_trimNeedsVPartAndNeverAllocates(t *testing.T) {
	trimmedCases := 0
	for _, c := range fusedGateCases() {
		if c.tail < FusedAttnTrimMin {
			continue
		}
		in := c.inputs()
		full := NewFusedAttnScratch(c.kt, c.hd)
		bare := &FusedAttnScratch{SBlk: full.SBlk, Tmp: full.Tmp, Acc: full.Acc, MRun: full.MRun, LRun: full.LRun}
		run := func(sc *FusedAttnScratch) ([]float32, int) {
			m := newCountingMM()
			ch := make([]float32, c.kt*c.hd)
			if !AttendTileFused(m.mm, in.qh, in.kh, in.vBlk, ch, sc, c.kt, c.hd, c.nKeys, c.scale, in.lo, in.hi) {
				t.Fatalf("%s kt=%d hd=%d nKeys=%d: declined", c.name, c.kt, c.hd, c.nKeys)
			}
			return ch, m.outputs
		}
		withV, nWith := run(full)
		without, nWithout := run(bare)
		if i := firstBitDiff(withV, without); i >= 0 {
			t.Fatalf("%s kt=%d hd=%d nKeys=%d tail=%d: a scratch without VPart differs at ch[%d]", c.name, c.kt, c.hd, c.nKeys, c.tail, i)
		}
		if nWith > nWithout {
			t.Fatalf("%s kt=%d hd=%d nKeys=%d tail=%d: the trimming scratch asked the matmul for more outputs (%d) than the bare one (%d)",
				c.name, c.kt, c.hd, c.nKeys, c.tail, nWith, nWithout)
		}
		if nWith < nWithout {
			trimmedCases++
		}
		for name, sc := range map[string]*FusedAttnScratch{"with VPart": full, "without VPart": bare} {
			mm := newCountingMM().mm
			ch := make([]float32, c.kt*c.hd)
			if n := testing.AllocsPerRun(3, func() {
				AttendTileFused(mm, in.qh, in.kh, in.vBlk, ch, sc, c.kt, c.hd, c.nKeys, c.scale, in.lo, in.hi)
			}); n != 0 {
				t.Fatalf("%s kt=%d hd=%d nKeys=%d, scratch %s: %v allocations a call, want none", c.name, c.kt, c.hd, c.nKeys, name, n)
			}
		}
	}
	if trimmedCases == 0 {
		t.Fatal("no case asked the matmul for fewer outputs with VPart: the trim is not being taken")
	}
}

// TestAttendTileFused_noTrimNearTheLastKey holds the rule FusedAttnTrimMin gives a caller: a tile whose rows all see to
// within FusedAttnTrimMin keys of the last key has no block trimmed, so a scratch with VPart asks the matmul for exactly
// what a scratch without it does. The tiles are cuts of a causal sweep of at most FusedAttnTrimMin rows that ends at the
// last key, with the last key on either side of a key-block boundary. One key further and the trim fires, which is what
// shows the count would see it.
func TestAttendTileFused_noTrimNearTheLastKey(t *testing.T) {
	fill := func(r *rand.Rand, i int) float32 { return float32(r.NormFloat64()) * 0.1 }
	// outputs is how many outputs the tile asks the matmul for with a scratch that can trim and with one that cannot.
	outputs := func(c fusedCase) (with, without int) {
		in := c.inputs()
		run := func(sc *FusedAttnScratch) ([]float32, int) {
			m := newCountingMM()
			ch := make([]float32, c.kt*c.hd)
			if !AttendTileFused(m.mm, in.qh, in.kh, in.vBlk, ch, sc, c.kt, c.hd, c.nKeys, c.scale, in.lo, in.hi) {
				t.Fatalf("kt=%d hd=%d nKeys=%d tail=%d: declined", c.kt, c.hd, c.nKeys, c.tail)
			}
			return ch, m.outputs
		}
		full := NewFusedAttnScratch(c.kt, c.hd)
		a, with := run(full)
		b, without := run(&FusedAttnScratch{SBlk: full.SBlk, Tmp: full.Tmp, Acc: full.Acc, MRun: full.MRun, LRun: full.LRun})
		if i := firstBitDiff(a, b); i >= 0 {
			t.Fatalf("kt=%d hd=%d nKeys=%d tail=%d: the two scratches differ at ch[%d]", c.kt, c.hd, c.nKeys, c.tail, i)
		}
		return with, without
	}
	tiles := 0
	for _, nKeys := range []int{FusedAttnTrimMin, FusedAttnTrimMin + 1, FusedAttnKeyBlock, FusedAttnKeyBlock + 1, 1100} {
		for _, rows := range []int{1, 16, 33, FusedAttnTrimMin} {
			for _, kt := range []int{1, fusedRowTile, rows} {
				kt = min(kt, rows)
				// The tiles of kt rows cut from the sweep's last `rows` rows, the first of them and then every third: tail is
				// the keys after a tile's last row, and the sweep's first tile has the most.
				for tail := rows - kt; tail >= 0; tail -= 3 * kt {
					c := fusedCase{"sweep", kt, 64, nKeys, 0, 64, 0.125, 0, fill, tail}
					if with, without := outputs(c); with != without {
						t.Fatalf("nKeys=%d rows=%d kt=%d tail=%d: with VPart the matmul was asked for %d outputs, without %d: a block was trimmed",
							nKeys, rows, kt, tail, with, without)
					}
					tiles++
				}
			}
		}
	}
	if tiles == 0 {
		t.Fatal("no tile ran")
	}
	// The bound is tight: a row with FusedAttnTrimMin keys past it, its last visible key ending a fusedKeyAlign group, is
	// trimmed. Without this arm the loop above could pass on a kernel that never trims.
	edge := fusedCase{"edge", 1, 64, FusedAttnTrimMin + fusedKeyAlign, 0, 64, 0.125, 0, fill, FusedAttnTrimMin}
	if with, without := outputs(edge); with >= without {
		t.Fatalf("a row %d keys from the last key was not trimmed (%d outputs with VPart, %d without): the count above cannot see a trim",
			FusedAttnTrimMin, with, without)
	}
}

// TestAttendTileFused_rowSplitInvariant holds the property the row tiling rests on: a tile's rows computed together, one
// at a time, or in any other split give the same bits. It runs each split through the exported entry, so it covers
// whatever tiling the kernel does inside as well.
func TestAttendTileFused_rowSplitInvariant(t *testing.T) {
	for _, c := range fusedGateCases() {
		if c.kt < 31 {
			continue
		}
		in := c.inputs()
		whole := make([]float32, c.kt*c.hd)
		if !AttendTileFused(linalg.MatmulBT, in.qh, in.kh, in.vBlk, whole, NewFusedAttnScratch(c.kt, c.hd), c.kt, c.hd, c.nKeys, c.scale, in.lo, in.hi) {
			t.Fatalf("%s kt=%d hd=%d nKeys=%d: declined", c.name, c.kt, c.hd, c.nKeys)
		}
		for _, step := range []int{1, 5, 32, 47} {
			split := make([]float32, c.kt*c.hd)
			sc := NewFusedAttnScratch(step, c.hd)
			for r0 := 0; r0 < c.kt; r0 += step {
				r1 := min(r0+step, c.kt)
				if !AttendTileFused(linalg.MatmulBT, in.qh[r0*c.hd:r1*c.hd], in.kh, in.vBlk, split[r0*c.hd:r1*c.hd], sc,
					r1-r0, c.hd, c.nKeys, c.scale, in.lo[r0:r1], in.hi[r0:r1]) {
					t.Fatalf("%s kt=%d hd=%d nKeys=%d: declined rows [%d,%d)", c.name, c.kt, c.hd, c.nKeys, r0, r1)
				}
			}
			if i := firstBitDiff(whole, split); i >= 0 {
				t.Fatalf("%s kt=%d hd=%d nKeys=%d tail=%d: rows %d at a time differ from the whole tile at ch[%d]: %08x != %08x",
					c.name, c.kt, c.hd, c.nKeys, c.tail, step, i, math.Float32bits(split[i]), math.Float32bits(whole[i]))
			}
		}
	}
}

// TestAttendTileFused_gateSeesAnUnalignedTrim is the break-it-first for the key-block trim (CONTRIBUTING.md): with the trim
// cut at the last visible key instead of a multiple of fusedKeyAlign, a kept column leaves MatmulBT's vector body and a kept
// AV term leaves its lane, and the bit gate must see it. It also holds the production settings equal to the reference on the
// same cases, so the two halves fail together if the cases stop reaching a trimmed block.
func TestAttendTileFused_gateSeesAnUnalignedTrim(t *testing.T) {
	trimmed, caught := 0, 0
	for _, c := range fusedGateCases() {
		if c.tail < FusedAttnTrimMin {
			continue
		}
		trimmed++
		in := c.inputs()
		want := c.reference(in)
		run := func(o fusedOpts) []float32 {
			ch := make([]float32, c.kt*c.hd)
			if !attendTileFused(linalg.MatmulBT, in.qh, in.kh, in.vBlk, ch, NewFusedAttnScratch(c.kt, c.hd), c.kt, c.hd, c.nKeys, c.scale, in.lo, in.hi, o) {
				t.Fatalf("%s kt=%d hd=%d nKeys=%d: declined", c.name, c.kt, c.hd, c.nKeys)
			}
			return ch
		}
		if i := firstBitDiff(want, run(fusedDefaults(false))); i >= 0 {
			t.Fatalf("%s kt=%d hd=%d nKeys=%d tail=%d: production settings differ from the reference at ch[%d]", c.name, c.kt, c.hd, c.nKeys, c.tail, i)
		}
		broken := fusedDefaults(false)
		broken.keyAlign, broken.trimMin = 1, 1
		if firstBitDiff(want, run(broken)) >= 0 {
			caught++
		}
	}
	if trimmed == 0 {
		t.Fatal("no gate case ends mid-prefix, so no key block is trimmed")
	}
	if k := linalg.ActiveKernels(); k.Arch == "amd64" && !slices.Contains(k.Active, "avx2") {
		// MatmulBT's pure-Go kernel adds a dot's terms in k order, so where a trimmed block ends cannot change a bit:
		// the alignment matters to the vector kernels alone, and an unaligned trim has nothing to break here.
		t.Logf("no vector MatmulBT kernel: unaligned trim differs on %d of %d trimmed cases, none required", caught, trimmed)
		return
	}
	if caught == 0 {
		t.Fatalf("an unaligned trim matched the reference on all %d trimmed cases: the bit gate cannot see the alignment", trimmed)
	}
	t.Logf("unaligned trim caught on %d of %d trimmed cases", caught, trimmed)
}

// TestAttendTileFused_matchesAcc64WithinCosine is the SANITY BOUND, not a bit gate. 0.9982 is P19's
// own measured model-level figure for acc64-vs-fused; the fused path is documented non-identical to
// acc64, so this can only ever say "still the same kernel, not a different one", and it is recorded
// as such.
func TestAttendTileFused_matchesAcc64WithinCosine(t *testing.T) {
	const kt, hd, nKeys, kvDim, kvh = 8, 128, 700, 128, 0
	r := rand.New(rand.NewSource(99))
	keys := make([]float32, nKeys*kvDim)
	vals := make([]float32, nKeys*kvDim)
	for i := range keys {
		keys[i] = float32(r.NormFloat64())
		vals[i] = float32(r.NormFloat64())
	}
	qh := make([]float32, kt*hd)
	for i := range qh {
		qh[i] = float32(r.NormFloat64())
	}
	lo := make([]int, kt)
	hi := make([]int, kt)
	for i := range kt {
		hi[i] = nKeys - kt + i
	}
	scale := 1 / math.Sqrt(float64(hd))

	kh := make([]float32, nKeys*hd)
	vBlk := make([]float32, hd*nKeys)
	GatherVBlockMajor(kh, vBlk, keys, vals, kvh, hd, kvDim, nKeys)
	got := make([]float32, kt*hd)
	sc := NewFusedAttnScratch(kt, hd)
	if !AttendTileFused(linalg.MatmulBT, qh, kh, vBlk, got, sc, kt, hd, nKeys, scale, lo, hi) {
		t.Fatal("declined")
	}

	// Materialized acc64 reference: QK -> scaled softmax -> AV, the schedule fusion replaces.
	// Called exactly as goinfer's materialized path calls them (forwardn.go), strides and all.
	scores := make([]float32, kt*nKeys)
	MatmulQKAcc64(qh, keys, scores, kt, hd, nKeys, kvh*hd, kvDim)
	for i := range kt {
		row := scores[i*nKeys : i*nKeys+nKeys]
		lim := hi[i] + 1
		mx := float32(math.Inf(-1))
		for j := range lim {
			row[j] = float32(float64(row[j]) * scale)
			if row[j] > mx {
				mx = row[j]
			}
		}
		var sum float64
		for j := range lim {
			e := math.Exp(float64(row[j] - mx))
			row[j] = float32(e)
			sum += e
		}
		inv := float32(1 / sum)
		for j := range lim {
			row[j] *= inv
		}
		for j := lim; j < nKeys; j++ {
			row[j] = 0
		}
	}
	want := make([]float32, kt*hd)
	avAcc := make([]float64, hd)
	MatmulAVAcc64(scores, vals, want, avAcc, kt, nKeys, hd, kvh*hd, kvDim)

	for i := range kt {
		var dot, na, nb float64
		for d := range hd {
			x, y := float64(got[i*hd+d]), float64(want[i*hd+d])
			dot += x * y
			na += x * x
			nb += y * y
		}
		cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
		if cos < 0.9982 {
			t.Errorf("row %d: cosine %.9f vs acc64 below the 0.9982 sanity bound", i, cos)
		}
	}
}
