package bitvec

import (
	"math/bits"

	"github.com/townsendmerino/aikit/v2/linalg/internal/shape"
)

// Binary (1-bit) quantization: each float32 component becomes one sign bit, and
// the similarity proxy is the Hamming distance between the packed codes.
//
// The geometry it rests on: for unit vectors the expected Hamming distance
// between sign codes is proportional to the ANGLE between them
// (Goemans–Williamson / SimHash, E[H]/dim = θ/π), so ordering by ascending
// Hamming distance approximates ordering by descending cosine. It is a
// monotone-in-expectation proxy, not an exact one — which is why the only
// intended use is a PREFILTER whose survivors get rescored exactly
// (ann.FlatBinary).
//
// The point is the memory traffic. A float32 dot at dim 768 reads 3072 B per
// candidate; the packed code reads 96 B — 32× less — and the whole corpus'
// codes fit where 1/32nd of it used to.

// PackSignBitsRow packs the sign bits of v into dst, one bit per component,
// LSB-first within each word: bit (i%64) of dst[i/64] is 1 iff v[i] >= 0.
// dst must hold at least PackedWords(len(v)) words, and is fully written
// (trailing bits of the last word are zeroed), so it may be reused.
//
// Zero maps to 1, matching math.Signbit's "is it negative" reading. Which side
// zero falls on does not matter for retrieval — it must only be CONSISTENT
// between the query and the corpus, and both go through this function.
//
// Output contract: zeroes dst internally; do not pre-zero. PackSignBitsRow clears dst[:(len(v)+63)/64] before OR-ing sign bits in; PackSignBits does
// this per row.
func PackSignBitsRow(dst []uint64, v []float32) {
	w := PackedWords(len(v))
	clear(dst[:w])
	for i, x := range v {
		if x >= 0 {
			dst[i>>6] |= 1 << uint(i&63)
		}
	}
}

// PackedWords is the number of uint64 words one dim-component code occupies.
func PackedWords(dim int) int { return (dim + 63) / 64 }

// PackSignBits packs a row-major [n, dim] float32 block into [n, words] codes.
//
// Output contract: zeroes dst internally; do not pre-zero. PackSignBitsRow clears dst[:(len(v)+63)/64] before OR-ing sign bits in; PackSignBits does
// this per row.
func packSignBits(dst []uint64, src []float32, n, dim int) {
	w := PackedWords(dim)
	for i := range n {
		PackSignBitsRow(dst[i*w:(i+1)*w], src[i*dim:(i+1)*dim])
	}
}

// HammingRows computes dst[i] = popcount(q ^ codes[i·words:]) for i in [0, n).
//
// dst is uint16 because the distance is bounded by dim, and a narrow
// destination is the point: the caller scans it right after this returns, and
// at n = 10⁶ the difference is a 2 MB pass instead of 8 MB.
//
// q must hold at least words words (only q[:words] is read), codes at least
// n·words and dst at least n; a shorter slice or a negative words or n panics
// in every build, before any kernel runs, since the assembly kernels trust
// the lengths.
//
// Output contract: overwrites dst; do not pre-zero. Covers dst[:n].
func HammingRows(q, codes []uint64, words, n int, dst []uint16) {
	if words < 0 || n < 0 {
		panic("linalg: HammingRows negative dims")
	}
	if n == 0 || words == 0 {
		return
	}
	shape.RequireLen("HammingRows", "q", len(q), words)
	shape.RequireLen("HammingRows", "codes", len(codes), shape.Mul(n, words))
	shape.RequireLen("HammingRows", "dst", len(dst), n)
	hammingRows(q, codes, words, n, dst)
}

// hammingRowsGeneric is the portable implementation, and the reference the
// arch-specific kernels are tested against.
//
// The word count is a compile-time-unknown but tiny loop bound (12 at dim 768),
// so the inner loop is where all the time goes: two loads, an XOR and a
// popcount per word.
func hammingRowsGeneric(q, codes []uint64, words, n int, dst []uint16) {
	if n <= 0 || words <= 0 {
		return
	}
	dst = dst[:n:n]
	c := codes[: n*words : n*words]
	switch words {
	case 4:
		q0, q1, q2, q3 := q[0], q[1], q[2], q[3]
		for i := range n {
			base := i * 4
			s := bits.OnesCount64(c[base+0]^q0) +
				bits.OnesCount64(c[base+1]^q1) +
				bits.OnesCount64(c[base+2]^q2) +
				bits.OnesCount64(c[base+3]^q3)
			dst[i] = uint16(s)
		}
	case 12:
		q0, q1, q2, q3 := q[0], q[1], q[2], q[3]
		q4, q5, q6, q7 := q[4], q[5], q[6], q[7]
		q8, q9, q10, q11 := q[8], q[9], q[10], q[11]
		for i := range n {
			base := i * 12
			s := bits.OnesCount64(c[base+0]^q0) +
				bits.OnesCount64(c[base+1]^q1) +
				bits.OnesCount64(c[base+2]^q2) +
				bits.OnesCount64(c[base+3]^q3) +
				bits.OnesCount64(c[base+4]^q4) +
				bits.OnesCount64(c[base+5]^q5) +
				bits.OnesCount64(c[base+6]^q6) +
				bits.OnesCount64(c[base+7]^q7) +
				bits.OnesCount64(c[base+8]^q8) +
				bits.OnesCount64(c[base+9]^q9) +
				bits.OnesCount64(c[base+10]^q10) +
				bits.OnesCount64(c[base+11]^q11)
			dst[i] = uint16(s)
		}
	default:
		for i := range n {
			base := i * words
			s := 0
			for j, qj := range q[:words] {
				s += bits.OnesCount64(c[base+j] ^ qj)
			}
			dst[i] = uint16(s)
		}
	}
}
