package attn

// softmaxExpNEON runs whole blocks of four values from row (n4 blocks) through math.Exp's main path two lanes at a time, storing
// float32(exp(x - shift)) in place and adding each exp to sum in ascending order. It stops before the first block holding a value it
// does not take (softmax_exp_acc64_arm64.s) and returns the values it wrote, the running sum and whether it stopped there.
//
//go:noescape
func softmaxExpNEON(row *float32, n4 int, shift, sum float64) (done int, partial float64, declined bool)

// softmaxExpBlocks is SoftmaxExpAcc64's vector step: whole blocks of four through softmaxExpNEON.
func softmaxExpBlocks(row []float32, shift, sum float64) (done int, partial float64, declined bool) {
	if len(row) < 4 {
		return 0, sum, false
	}
	return softmaxExpNEON(&row[0], len(row)/4, shift, sum)
}
