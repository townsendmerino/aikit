package encoder

import (
	"os"
	"path/filepath"
	"testing"
)

// loadBERT treats the tokenizer as best-effort, so BERT.tok is nil when
// tokenizer.json is absent or is one embed cannot parse. Embed on pre-tokenized
// ids still works; everything that tokenizes text must return an error.

// TestLoadCrossEncoder_noTokenizerErrors: every CrossEncoder call tokenizes, so the
// load itself fails.
func TestLoadCrossEncoder_noTokenizerErrors(t *testing.T) {
	for _, tc := range []struct{ name, tokenizerJSON string }{
		{"tokenizer.json absent", ""},
		// A tokenizer.json embed cannot parse (WordLevel model) also leaves tok nil.
		{"tokenizer.json unsupported", `{"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := ckptBERTDir(t, ckptBERTOpts{D: 8, heads: 2, I: 8, layers: 1, maxPos: 16, crossEncoder: true})
			if tc.tokenizerJSON != "" {
				if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(tc.tokenizerJSON), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			mustNotPanic(t, "LoadCrossEncoder", func() {
				ce, err := LoadCrossEncoder(dir)
				if err == nil {
					ce.Close()
					t.Errorf("LoadCrossEncoder succeeded with no usable tokenizer")
				}
			})
		})
	}
	// Control: the same checkpoint with the tokenizer loads.
	dir := ckptBERTDir(t, ckptBERTOpts{D: 8, heads: 2, I: 8, layers: 1, maxPos: 16, crossEncoder: true, tokenizer: true})
	ce, err := LoadCrossEncoder(dir)
	if err != nil {
		t.Fatalf("control: %v", err)
	}
	ce.Close()
}

// TestSPLADEExpand_noTokenizerErrors: LoadSPLADE succeeds without a tokenizer and
// Expand returns an error.
func TestSPLADEExpand_noTokenizerErrors(t *testing.T) {
	dir := ckptBERTDir(t, ckptBERTOpts{D: 8, heads: 2, I: 8, layers: 1, maxPos: 16, splade: true})
	s, err := LoadSPLADE(dir) // no tokenizer.json in dir
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	mustNotPanic(t, "SPLADE.Expand", func() {
		if _, err := s.Expand("a b c"); err == nil {
			t.Errorf("Expand succeeded with no tokenizer")
		}
	})
}
