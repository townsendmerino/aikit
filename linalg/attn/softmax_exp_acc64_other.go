//go:build !amd64

package attn

// softmaxExpBlocks has no vector port off amd64: SoftmaxExpAcc64's loop runs math.Exp on every value.
func softmaxExpBlocks(row []float32, shift, sum float64) (done int, partial float64, declined bool) {
	return 0, sum, false
}
