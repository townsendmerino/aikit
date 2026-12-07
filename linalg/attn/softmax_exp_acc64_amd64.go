//go:build amd64

package attn

import "github.com/townsendmerino/aikit/v2/internal/cpufeat"

// softmaxExpAVX2 runs whole blocks of four values from row (n4 blocks) through math.Exp's FMA path four lanes at a time, storing
// float32(exp(x - shift)) in place and adding each exp to sum in ascending order. It stops before the first block holding a value
// outside [-708, 709] after the shift and returns the values it wrote, the running sum and whether it stopped there.
// Only safe when cpufeat.HasAVX2.
//
//go:noescape
func softmaxExpAVX2(row *float32, n4 int, shift, sum float64) (done int, partial float64, declined bool)

// softmaxExpBlocks is SoftmaxExpAcc64's vector step: whole blocks of four through softmaxExpAVX2.
func softmaxExpBlocks(row []float32, shift, sum float64) (done int, partial float64, declined bool) {
	if !cpufeat.HasAVX2 || len(row) < 4 {
		return 0, sum, false
	}
	return softmaxExpAVX2(&row[0], len(row)/4, shift, sum)
}
