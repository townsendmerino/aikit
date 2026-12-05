package encoder

import "testing"

// TestValidateDims covers the shared helper directly rather than only through
// each Load path's own switch — bert.go/gte.go/weights.go have no unit tests
// of their own rejection switches (only full-checkpoint parity tests, which
// always pass a valid config), so this is the actual gate on validateDims's
// four cases.
func TestValidateDims(t *testing.T) {
	// A valid RoPE config: 768/12 = 64, even.
	if err := validateDims("T", 768, 12, 12, 3072, true); err != nil {
		t.Fatalf("valid config rejected: %v", err)
	}
	// Same, non-RoPE caller.
	if err := validateDims("T", 768, 12, 12, 3072, false); err != nil {
		t.Fatalf("valid config rejected (no RoPE): %v", err)
	}

	for _, tc := range []struct {
		name                                string
		hidden, heads, layers, intermediate int
		requireEvenHeadDim                  bool
	}{
		{"zero hidden", 0, 12, 12, 3072, false},
		{"zero heads", 768, 0, 12, 3072, false},
		{"zero layers", 768, 12, 0, 3072, false},
		{"zero intermediate", 768, 12, 12, 0, false},
		{"negative layers", 32, 2, -1, 48, true},
		{"negative heads", 32, -2, 1, 48, true},
		{"negative heads (no RoPE)", 32, -2, 1, 48, false},
		{"negative intermediate", 32, 2, 1, -48, false},
		{"negative hidden and heads", -32, -2, 1, 48, true},
		{"not divisible", 769, 12, 12, 3072, false},
		// 768/256 = 3, odd; RoPE required.
		{"odd head dim, RoPE required", 768, 256, 12, 3072, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if err := validateDims("T", tc.hidden, tc.heads, tc.layers, tc.intermediate, tc.requireEvenHeadDim); err == nil {
				t.Errorf("expected an error, got nil")
			}
		})
	}

	// The one case that must NOT reject: an odd head dim when the caller
	// doesn't need RoPE (BERT's learned absolute positions never touch
	// rope.go, so nothing panics on an odd head dim).
	if err := validateDims("T", 768, 256, 12, 3072, false); err != nil {
		t.Errorf("odd head dim rejected for a non-RoPE caller: %v", err)
	}
}

// TestLoad_negativeDimsRejected: a negative config.json dim is an error at load,
// not a makeslice panic in the loader (layers) or a slice panic on the first
// Encode (heads, which no tensor shape depends on).
func TestLoad_negativeDimsRejected(t *testing.T) {
	cases := []struct {
		name string
		load func(t *testing.T) error
	}{
		{"LoadWeights n_layer=-1", func(t *testing.T) error {
			_, err := LoadWeights(ckptNomicDir(t, 32, 2, 48, -1, nil, true))
			return err
		}},
		{"Load n_head=-2", func(t *testing.T) error {
			m, err := Load(ckptNomicDir(t, 32, 2, 48, 1, map[string]any{"n_head": -2}, true))
			if err == nil {
				m.Close()
			}
			return err
		}},
		{"LoadBERT num_hidden_layers=-1", func(t *testing.T) error {
			b, err := LoadBERT(ckptBERTDir(t, ckptBERTOpts{D: 32, heads: 2, I: 48, layers: -1, maxPos: 16, tokenizer: true}))
			if err == nil {
				b.Close()
			}
			return err
		}},
		{"LoadBERT num_attention_heads=-2", func(t *testing.T) error {
			b, err := LoadBERT(ckptBERTDir(t, ckptBERTOpts{D: 32, heads: 2, I: 48, layers: 1, maxPos: 16, tokenizer: true,
				cfgOverride: map[string]any{"num_attention_heads": -2}}))
			if err == nil {
				b.Close()
			}
			return err
		}},
	}
	for _, c := range cases {
		mustNotPanic(t, c.name, func() {
			if err := c.load(t); err == nil {
				t.Errorf("%s: loaded without error", c.name)
			}
		})
	}
	// Control: the same fixtures with positive dims load.
	m, err := Load(ckptNomicDir(t, 32, 2, 48, 1, nil, true))
	if err != nil {
		t.Fatalf("control Load: %v", err)
	}
	m.Close()
	b, err := LoadBERT(ckptBERTDir(t, ckptBERTOpts{D: 32, heads: 2, I: 48, layers: 1, maxPos: 16, tokenizer: true}))
	if err != nil {
		t.Fatalf("control LoadBERT: %v", err)
	}
	b.Close()
}
