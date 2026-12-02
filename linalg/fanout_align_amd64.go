//go:build amd64

package linalg

// fanoutAlign is the column multiple every fan-out grain starts on: 16 float32 outputs, one 64-byte cache
// line. An 8-column grain is half a line, so two workers would write the same output lines, once per column
// and activation row, and pass each line between their cores.
const fanoutAlign = 16
