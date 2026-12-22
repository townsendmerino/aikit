package ggmltab

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"
)

// TestFP4Scales_matchGGMLSource pins both scale decoders over all 256 inputs to ggml's C functions: each hash is the
// SHA-256 of the 256 results' f32 bits, little-endian, printed by scripts/oracle/fp4_scales_pin.c.
func TestFP4Scales_matchGGMLSource(t *testing.T) {
	for _, c := range []struct {
		name string
		f    func(uint8) float32
		want string
	}{
		{"E8M0ToF32Half (ggml_e8m0_to_fp32_half)", E8M0ToF32Half, "ce2e76164e8f7ad49e6c322ac935defdae65f2286a654765fdc00caf29ab37bd"},
		{"UE4M3ToF32Half (ggml_ue4m3_to_fp32)", UE4M3ToF32Half, "a3a15eb7d463cdbe19dc9da9fdfc3b3410e7b173efeb67e700a57200606a63ad"},
	} {
		b := make([]byte, 4*256)
		for x := range 256 {
			binary.LittleEndian.PutUint32(b[4*x:], math.Float32bits(c.f(uint8(x))))
		}
		sum := sha256.Sum256(b)
		if got := hex.EncodeToString(sum[:]); got != c.want {
			t.Errorf("%s: sha256 %s, want %s", c.name, got, c.want)
		}
	}
}

// TestE2M1Doubled_matchGGMLSource pins the table to ggml-common.h's kvalues_fp4, written out here as it is there.
func TestE2M1Doubled_matchGGMLSource(t *testing.T) {
	if want := [16]int8{0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}; E2M1Doubled != want {
		t.Fatalf("E2M1Doubled %v, want kvalues_fp4 %v", E2M1Doubled, want)
	}
}

// TestKValuesIQ4NL_matchGGMLSource pins the table to ggml-common.h's kvalues_iq4nl, written out here as it is there.
func TestKValuesIQ4NL_matchGGMLSource(t *testing.T) {
	if want := [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}; KValuesIQ4NL != want {
		t.Fatalf("KValuesIQ4NL %v, want kvalues_iq4nl %v", KValuesIQ4NL, want)
	}
}
