package tokenizer

import (
	"encoding/json"
	"slices"
	"testing"
)

// Every "want" in this file is HF `tokenizers` (0.22.2) on the same synthetic vocab the test builds:
//
//	from tokenizers import Tokenizer, models, pre_tokenizers, AddedToken
//	def b2u():
//	    bs = list(range(ord("!"), ord("~")+1)) + list(range(0xA1, 0xAC+1)) + list(range(0xAE, 0xFF+1))
//	    cs = bs[:]; n = 0
//	    for b in range(256):
//	        if b not in bs: bs.append(b); cs.append(256+n); n += 1
//	    return dict(zip(bs, [chr(c) for c in cs]))
//	B2U = b2u(); G = "Ġ"; A = "Â"; L = "ł"
//	merges = [("'", "t"), ("'", "s"), (G, "'"), (A, L), (A+L, A+L), (G, A), ("t","i"), ("ti","t"), ("l","e"), ("tit","le")]
//	bv = ["<s>","<pad>","</s>","<unk>","<mask>"] + [B2U[b] for b in range(256)] + [a+b for a,b in merges]
//	bp = Tokenizer(models.BPE({t:i for i,t in enumerate(bv)}, merges))
//	bp.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=APS)
//	bp.add_special_tokens(["<s>","<pad>","</s>","<unk>", AddedToken("<mask>", lstrip=LS, rstrip=RS, special=True)])
//	pre_tokenizers.ByteLevel(add_prefix_space=False).pre_tokenize_str(text)   # pieces, shown un-byte-mapped
//	bp.encode(text, add_special_tokens=False).ids
//
// The merge list is a ten-entry subset shaped like GPT-2/RoBERTa's ("'t", "'s", "Ġ'", the NBSP token "Âł" and its
// doubling "ÂłÂł", "ĠÂ", "title"), in GPT-2's relative order.

// bpeTestOpts are the knobs of syntheticBPETokenizer: the ByteLevel add_prefix_space flag and <mask>'s strip flags.
type bpeTestOpts struct{ prefixSpace, lstrip, rstrip bool }

// syntheticBPETokenizer builds the tokenizer.json described above and loads it through parseTokenizer.
func syntheticBPETokenizer(t *testing.T, o bpeTestOpts) *Tokenizer {
	t.Helper()
	b2r := bytesToUnicode()
	vocab := map[string]int32{"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4}
	for b := range 256 {
		vocab[string(b2r[b])] = int32(5 + b)
	}
	const G, A, L = "Ġ", "Â", "ł"
	pairs := [][2]string{{"'", "t"}, {"'", "s"}, {G, "'"}, {A, L}, {A + L, A + L}, {G, A}, {"t", "i"}, {"ti", "t"}, {"l", "e"}, {"tit", "le"}}
	var merges []string
	for i, p := range pairs {
		vocab[p[0]+p[1]] = int32(261 + i)
		merges = append(merges, p[0]+" "+p[1])
	}
	doc := map[string]any{
		"added_tokens": []addedTokenJSON{{0, "<s>", true, false, false}, {1, "<pad>", true, false, false}, {2, "</s>", true, false, false},
			{3, "<unk>", true, false, false}, {4, "<mask>", true, o.lstrip, o.rstrip}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": o.prefixSpace, "trim_offsets": true, "use_regex": true},
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": merges},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	tk, err := parseTokenizer(data)
	if err != nil {
		t.Fatalf("parseTokenizer: %v", err)
	}
	if tk.bpe == nil {
		t.Fatal("not dispatched to the BPE backend")
	}
	return tk
}

// bpeCase is one input with HF's pre-tokenizer pieces (nil to skip that check) and ids.
type bpeCase struct {
	text   string
	pieces []string
	ids    []int32
}

func checkBPECases(t *testing.T, tk *Tokenizer, cases []bpeCase) {
	t.Helper()
	for _, c := range cases {
		if c.pieces != nil {
			if got := tk.bpe.preTokenize(c.text); !slices.Equal(got, c.pieces) {
				t.Errorf("preTokenize(%q)\n   got  %q\n   want %q (HF)", c.text, got, c.pieces)
			}
		}
		if got := tk.Encode(c.text); !slices.Equal(got, c.ids) {
			t.Errorf("Encode(%q)\n   got  %v\n   want %v (HF)", c.text, got, c.ids)
		}
	}
}

// TestBPEPreTokenize_whitespaceRunBeforeContraction: in `\s+(?!\S)` a whitespace run followed by a non-space gives
// back its last character, and the next match starts AT that character, where the contraction alternatives cannot
// apply: "    'title'" splits as " '", "title", not " 't", "itle". The indented `    'title': ...` line of a Python
// or JS dict is the common trigger.
func TestBPEPreTokenize_whitespaceRunBeforeContraction(t *testing.T) {
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{}), []bpeCase{
		{"x = {\n    'title': 1}",
			[]string{"x", " =", " {", "\n   ", " '", "title", "':", " 1", "}"},
			[]int32{125, 37, 66, 37, 128, 15, 37, 37, 37, 263, 270, 44, 63, 37, 54, 130}},
		{"a  's", []string{"a", " ", " '", "s"}, []int32{102, 37, 263, 120}},
	})
}

// TestBPEPreTokenize_unicodeWhitespace: the reference regex's \s is Unicode White_Space (U+0009..000D, U+0085,
// U+00A0, U+1680, U+2000..200A, U+2028, U+2029, U+202F, U+205F, U+3000), including \v; only the ASCII space is the
// optional leading space of a word.
func TestBPEPreTokenize_unicodeWhitespace(t *testing.T) {
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{}), []bpeCase{
		{"it 's", []string{"it", " ", "'s"}, []int32{110, 121, 264, 262}},
		{"a  b", []string{"a", " ", " ", "b"}, []int32{102, 264, 264, 103}},
		{"a  b", []string{"a", " ", " ", "b"}, []int32{102, 37, 264, 103}},
		{"x \v y", []string{"x", " \v", " y"}, []int32{125, 37, 16, 37, 126}},
	})
}

// TestBPE_addPrefixSpace: ByteLevel add_prefix_space=true prepends a space to every carve-out segment that does
// not already start with one (a tab still gets one), so "title" encodes as "Ġ", "title".
func TestBPE_addPrefixSpace(t *testing.T) {
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{prefixSpace: true}), []bpeCase{
		{"title", nil, []int32{37, 270}},
		{" title", nil, []int32{37, 270}},
		{"\ttitle", nil, []int32{37, 14, 270}},
		{"x <mask>", nil, []int32{37, 125, 37, 4}},
		{"<mask>title", nil, []int32{4, 37, 270}},
		{"a<mask> b", nil, []int32{37, 102, 4, 37, 103}},
	})
	// Break-it-first: the same file with the flag off must encode "title" without the space.
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{}), []bpeCase{{"title", nil, []int32{270}}})
}

// TestBPE_addedTokenStrip: an added token's lstrip/rstrip drops the Unicode whitespace before/after it, as RoBERTa's
// and granite's <mask> (lstrip=true) does in HF.
func TestBPE_addedTokenStrip(t *testing.T) {
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{}), []bpeCase{
		{"x <mask>", nil, []int32{125, 37, 4}}, // control: no strip flags
	})
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{lstrip: true}), []bpeCase{
		{"x <mask>", nil, []int32{125, 4}},
		{"x  <mask> title", nil, []int32{125, 4, 37, 270}},
		{"x\n<mask>", nil, []int32{125, 4}},
	})
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{prefixSpace: true, lstrip: true}), []bpeCase{
		{"x <mask>", nil, []int32{37, 125, 4}},
	})
	checkBPECases(t, syntheticBPETokenizer(t, bpeTestOpts{lstrip: true, rstrip: true}), []bpeCase{
		{"x <mask>  title", nil, []int32{125, 4, 270}},
		{"x <mask>　title", nil, []int32{125, 4, 270}},
		{"  <mask>", nil, []int32{4}},
	})
}

// TestBPE_useRegexFalseRejected: preTokenize always applies the GPT-2 split, so a ByteLevel pre-tokenizer with
// use_regex=false must fail the load rather than tokenize differently from HF.
func TestBPE_useRegexFalseRejected(t *testing.T) {
	doc := map[string]any{
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
		"model":         map[string]any{"type": "BPE", "vocab": map[string]int32{"a": 0}, "merges": []string{}},
	}
	data, err := json.Marshal(doc)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := parseTokenizer(data); err == nil {
		t.Fatal("parseTokenizer accepted ByteLevel use_regex=false")
	}
}
