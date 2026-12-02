package attn

import "math"

// SoftmaxExpAcc64 is the f64 softmax's exponent pass over one row of scores: it replaces each row[s] with
// float32(math.Exp(float64(row[s]) - shift)) and returns the sum of the f64 exps, added one at a time in ascending s from zero. Every
// stored value and the sum are bit-identical to that scalar loop (TestSoftmaxExpAcc64_matchesMathExp).
//
// On arm64, and on amd64 with AVX2 (which implies FMA, so math.Exp takes its FMA path), blocks of four replay math.Exp's own operations
// for that arch lane by lane (softmax_exp_acc64_arm64.s, softmax_exp_acc64_amd64.s). A block holding a shifted
// value the kernel does not take (one for which math.Exp may leave its main path; the .s files give each range) goes through math.Exp.
func SoftmaxExpAcc64(row []float32, shift float64) float64 {
	var sum float64
	s := 0
	for {
		done, partial, declined := softmaxExpBlocks(row[s:], shift, sum)
		s, sum = s+done, partial
		if !declined {
			break
		}
		for end := s + 4; s < end; s++ {
			e := math.Exp(float64(row[s]) - shift)
			row[s] = float32(e)
			sum += e
		}
	}
	for ; s < len(row); s++ {
		e := math.Exp(float64(row[s]) - shift)
		row[s] = float32(e)
		sum += e
	}
	return sum
}
