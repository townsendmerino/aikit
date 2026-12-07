package encoder

import "strconv"

var sinkF32 []float32

func shapeName(prefix string, n int) string {
	return prefix + strconv.Itoa(n)
}

func itoa(n int) string {
	return strconv.Itoa(n)
}
