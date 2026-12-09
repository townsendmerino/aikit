package tokenizer

import "testing"

// TestResolveUnkID covers the <unk>-id helper extracted from the BPE tokenizer
// parser (docs/internal/task-code-health.md §4.4). Like encoder's order_test,
// it exists because the tests that would otherwise reach this code are all
// checkpoint-gated and skip without testdata — the precedence rule below was
// unverified by any running test before this.
func TestResolveUnkID(t *testing.T) {
	cases := []struct {
		name  string
		added map[string]int32
		vocab map[string]int32
		want  int32
	}{
		{"added wins over vocab", map[string]int32{"<unk>": 7}, map[string]int32{"<unk>": 3}, 7},
		{"falls back to vocab", map[string]int32{}, map[string]int32{"<unk>": 3}, 3},
		{"absent everywhere is 0", map[string]int32{"a": 1}, map[string]int32{"b": 2}, 0},
		{"nil maps are 0", nil, nil, 0},
		{"a real id of 0 is indistinguishable from absent, by design", map[string]int32{"<unk>": 0}, nil, 0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if got := resolveUnkID(c.added, c.vocab); got != c.want {
				t.Errorf("got %d, want %d", got, c.want)
			}
		})
	}
}

// TestUnknownID covers the declared unknown token per backend: WordPiece and
// Unigram always declare one; BPE declares one only when model.unk_token is set
// and resolves, added tokens before the vocab.
func TestUnknownID(t *testing.T) {
	uni := syntheticUnigramTokenizer(t, false)
	if id, ok := uni.UnknownID(); !ok || id != uni.UnkID() {
		t.Errorf("unigram: UnknownID() = %d, %v, want %d, true", id, ok, uni.UnkID())
	}

	wp, err := parseTokenizer([]byte(`{"added_tokens":[{"id":0,"content":"[PAD]"},{"id":3,"content":"[UNK]"}],
		"normalizer":{"type":"BertNormalizer","lowercase":true},"pre_tokenizer":{"type":"BertPreTokenizer"},
		"model":{"type":"WordPiece","unk_token":"[UNK]","vocab":{"[PAD]":0,"a":1,"b":2,"[UNK]":3}}}`))
	if err != nil {
		t.Fatal(err)
	}
	if id, ok := wp.UnknownID(); !ok || id != 3 {
		t.Errorf("wordpiece: UnknownID() = %d, %v, want 3, true", id, ok)
	}

	bpe := func(model, added string) *Tokenizer {
		t.Helper()
		tk, err := parseTokenizer([]byte(`{"added_tokens":[` + added + `],"pre_tokenizer":{"type":"ByteLevel"},
			"model":{"type":"BPE","merges":[],"vocab":{"a":0,"<unk>":1,"b":2}` + model + `}}`))
		if err != nil {
			t.Fatal(err)
		}
		return tk
	}
	cases := []struct {
		name, model, added string
		wantID             int32
		wantOK             bool
	}{
		{"unk_token absent", ``, ``, 0, false},
		{"unk_token null", `,"unk_token":null`, ``, 0, false},
		{"unk_token in the vocab", `,"unk_token":"<unk>"`, ``, 1, true},
		{"an added token wins over the vocab", `,"unk_token":"<unk>"`, `{"id":7,"content":"<unk>"}`, 7, true},
		{"unk_token names no known token", `,"unk_token":"[UNK]"`, ``, 0, false},
		{"id 0 is a real id", `,"unk_token":"a"`, ``, 0, true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if id, ok := bpe(c.model, c.added).UnknownID(); id != c.wantID || ok != c.wantOK {
				t.Errorf("UnknownID() = %d, %v, want %d, %v", id, ok, c.wantID, c.wantOK)
			}
		})
	}
}
