//go:build !amd64

package linalg

// fanoutAlign is the column multiple every fan-out grain starts on: the blocked f32 kernel's 8-column group.
const fanoutAlign = 8
