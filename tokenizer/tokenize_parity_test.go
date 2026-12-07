package tokenizer

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"slices"
	"testing"
)

// Parity tests for the WordPiece normalizer (cleanText, isControl), the Unigram Metaspace pre-tokenizer
// (metaspaceSplit) and the added-token carve-out (encodeAddedCarve). Every "want" is HF `tokenizers` on the same
// synthetic tokenizer the test builds; the generating snippets are quoted above each test.

// TestWordPiece_privateUseCleaned: HF's BertNormalizer.clean_text drops every char whose general category is
// "Other" as the unicode_categories crate defines is_other: Cc, Cf and Co (private use). A private-use character
// that survived normalization would never match the vocab and would turn the word it touches into [UNK]. Private-use
// code points are ordinary in indexed text: Nerd Font / Powerline glyphs (U+E0A0) and the Apple logo U+F8FF.
//
//	from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
//	wv = ["[PAD]","[UNK]","[CLS]","[SEP]","[MASK]","hello","##world","world","x","git","##hub","branch","main"]
//	wp = Tokenizer(models.WordPiece({t:i for i,t in enumerate(wv)}, unk_token="[UNK]", max_input_chars_per_word=100))
//	wp.normalizer = normalizers.BertNormalizer(clean_text=True, handle_chinese_chars=True, strip_accents=None, lowercase=True)
//	wp.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
//	wp.add_special_tokens(["[PAD]","[UNK]","[CLS]","[SEP]","[MASK]"])
//	wp.encode(text, add_special_tokens=False).ids
func TestWordPiece_privateUseCleaned(t *testing.T) {
	words := []string{"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "##world", "world", "x", "git", "##hub", "branch", "main"}
	vocab := map[string]int32{}
	for i, w := range words {
		vocab[w] = int32(i)
	}
	type added struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
	}
	doc := map[string]any{
		"added_tokens":  []added{{0, "[PAD]", true}, {1, "[UNK]", true}, {2, "[CLS]", true}, {3, "[SEP]", true}, {4, "[MASK]", true}},
		"normalizer":    map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": nil, "lowercase": true},
		"pre_tokenizer": map[string]any{"type": "BertPreTokenizer"},
		"model": map[string]any{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
			"max_input_chars_per_word": 100, "vocab": vocab},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tk, err := parseTokenizer(data)
	if err != nil {
		t.Fatalf("parseTokenizer: %v", err)
	}
	cases := []struct {
		text string
		want []int32 // HF
	}{
		{"helloworld", []int32{5, 6}},    // HF: "helloworld" -> hello ##world
		{" x", []int32{8}},               // Apple logo, standalone: HF emits nothing for it
		{" main", []int32{12}},           // Powerline branch glyph before a branch name
		{"x \U000f0001 x", []int32{8, 8}}, // plane-15 private use
	}
	for _, c := range cases {
		if got := tk.Encode(c.text); !slices.Equal(got, c.want) {
			t.Errorf("Encode(%q): got %v, want %v (HF)", c.text, got, c.want)
		}
	}
}

// syntheticUnigramTokenizer builds a Unigram tokenizer.json with a rule-less Precompiled charsmap (a 256-unit
// all-zero double array: every lookup misses, in HF's trie walk and in firstPrefix alike) and either the XLM-R
// pre-tokenizer Sequence[WhitespaceSplit, Metaspace] (whitespaceSplit) or bge-m3's bare Metaspace.
func syntheticUnigramTokenizer(t *testing.T, whitespaceSplit bool) *Tokenizer {
	t.Helper()
	const M = "▁"
	blob := binary.LittleEndian.AppendUint32(nil, 1024)
	blob = append(blob, make([]byte, 1024)...)
	vocab := [][]any{{"<s>", 0.0}, {"<pad>", 0.0}, {"</s>", 0.0}, {"<unk>", 0.0}, {M, -3.0}, {M + "hello", -5.0}, {"hello", -6.0}, {M + "x", -4.0}, {"x", -4.5}}
	meta := map[string]any{"type": "Metaspace", "replacement": M, "prepend_scheme": "always", "split": true}
	pre := meta
	if whitespaceSplit {
		pre = map[string]any{"type": "Sequence", "pretokenizers": []any{map[string]any{"type": "WhitespaceSplit"}, meta}}
	}
	type added struct {
		ID      int32  `json:"id"`
		Content string `json:"content"`
		Special bool   `json:"special"`
		LStrip  bool   `json:"lstrip"`
	}
	doc := map[string]any{
		"added_tokens": []added{{0, "<s>", true, false}, {1, "<pad>", true, false}, {2, "</s>", true, false}, {3, "<unk>", true, false},
			{9, "<mask>", true, true}}, // lstrip=true, as XLM-R's <mask> is
		"normalizer":    map[string]any{"type": "Precompiled", "precompiled_charsmap": base64.StdEncoding.EncodeToString(blob)},
		"pre_tokenizer": pre,
		"model":         map[string]any{"type": "Unigram", "unk_id": 3, "vocab": vocab},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tk, err := parseTokenizer(data)
	if err != nil {
		t.Fatalf("parseTokenizer: %v", err)
	}
	if tk.uni == nil {
		t.Fatal("not dispatched to the Unigram backend")
	}
	return tk
}

// TestUnigram_literalMetaspaceNotDoublePrefixed: HF's Metaspace(prepend_scheme=always) prepends ▁ only when the
// piece does not already start with it, and splits before each ▁, on the WhitespaceSplit path (XLM-R / e5) as on the
// bare one (bge-m3). U+2581 (LOWER ONE EIGHTH BLOCK) starts every sparkline ("▁▂▃▅▇") and every SentencePiece token
// quoted in documentation ("▁Hello").
//
//	import struct
//	from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, AddedToken
//	M = "▁"; blob = struct.pack("<I", 1024) + b"\x00"*1024
//	uv = [("<s>",0.0),("<pad>",0.0),("</s>",0.0),("<unk>",0.0),(M,-3.0),(M+"hello",-5.0),("hello",-6.0),(M+"x",-4.0),("x",-4.5)]
//	ug = Tokenizer(models.Unigram(uv, unk_id=3, byte_fallback=False))
//	ug.normalizer = normalizers.Precompiled(blob)
//	ms = pre_tokenizers.Metaspace(replacement=M, prepend_scheme="always")
//	ug.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.WhitespaceSplit(), ms])   # or just ms for the bare test
//	ug.add_special_tokens(["<s>","<pad>","</s>","<unk>", AddedToken("<mask>", lstrip=True, special=True)])
//	ug.encode(text, add_special_tokens=False).ids
func TestUnigram_literalMetaspaceNotDoublePrefixed(t *testing.T) {
	tk := syntheticUnigramTokenizer(t, true)
	cases := []struct {
		text string
		want []int32 // HF
	}{
		{"hello", []int32{5}},       // control: agrees
		{"▁hello", []int32{5}},      // HF: same single "▁hello" piece
		{"x ▁hello", []int32{7, 5}}, // ... also mid-text
		{"▁▁x", []int32{4, 7}},      // HF splits on ▁ (MergedWithNext): "▁", "▁x"
	}
	for _, c := range cases {
		if got := tk.Encode(c.text); !slices.Equal(got, c.want) {
			t.Errorf("Encode(%q): got %v, want %v (HF)", c.text, got, c.want)
		}
	}
}

// TestUnigram_addedTokenLStrip: XLM-R-family tokenizers put lstrip on <mask>, so HF swallows the whitespace before
// the token; kept, it would become an extra "▁" token under a bare Metaspace (bge-m3).
func TestUnigram_addedTokenLStrip(t *testing.T) {
	tk := syntheticUnigramTokenizer(t, false)
	want := []int32{7, 9} // HF: "x <mask>" -> ▁x, <mask>
	if got := tk.Encode("x <mask>"); !slices.Equal(got, want) {
		t.Errorf("Encode(%q): got %v, want %v (HF)", "x <mask>", got, want)
	}
}
