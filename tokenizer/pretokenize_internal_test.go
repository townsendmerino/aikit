package tokenizer

import (
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode/utf8"
)

func loadTestTokenizer(t *testing.T) *Tokenizer {
	t.Helper()
	const p = "../testdata/model/tokenizer.json"
	if _, err := os.Stat(p); err != nil {
		t.Skipf("no tokenizer at %s", p)
	}
	tok, err := LoadTokenizer(p)
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func allRepoGoSources(tb testing.TB) [][]byte {
	tb.Helper()
	var out [][]byte
	err := filepath.WalkDir("..", func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			switch d.Name() {
			case ".git", "testdata", ".venv", "_to_delete":
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(p, ".go") {
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		out = append(out, b)
		return nil
	})
	if err != nil {
		tb.Fatal(err)
	}
	return out
}

func truncStr(s string) string {
	if len(s) > 120 {
		return s[:120] + "…"
	}
	return s
}

func TestPreTokenize_slicedMatchesRebuilt(t *testing.T) {
	tok := loadTestTokenizer(t)

	cases := []string{
		"", " ", "   \t\n ", "plain words here",
		"func Encode(text string) []float32 { return nil }",
		"a.b.c", "...", "!!!", "a!!b", "!a", "a!",
		"emoji 🙂 and 汉字 mixed", "naïve café", "«guillemets»", "—em—dash—",
		"trailing punct...", "...leading punct",
		"tabs\tand\nnewlines", "double  space",
	}
	for _, src := range allRepoGoSources(t) {
		cases = append(cases, string(src))
	}
	invalid := []string{"\xff", "ab\xffcd", "a\xc3", "\x80\x80", "ok \xf0\x9f then"}

	checked := 0
	for _, c := range cases {
		if !utf8.ValidString(c) {
			t.Fatalf("case %q is not valid UTF-8; it belongs in the invalid table", c)
		}
		got, want := tok.preTokenize(c), tok.preTokenizeRebuild(c)
		if !slices.Equal(got, want) {
			t.Fatalf("sliced and rebuilt disagree on %q:\n got %q\nwant %q", truncStr(c), got, want)
		}
		checked += len(want)
	}
	if checked < 100_000 {
		t.Fatalf("only %d tokens compared; the corpus is too small to be a gate", checked)
	}
	t.Logf("%d tokens compared across %d inputs", checked, len(cases))

	for _, c := range invalid {
		if utf8.ValidString(c) {
			t.Fatalf("case %q is valid UTF-8 and does not test the fallback", c)
		}
		if got, want := tok.preTokenize(c), tok.preTokenizeRebuild(c); !slices.Equal(got, want) {
			t.Fatalf("invalid-UTF-8 input %q did not take the rebuild path:\n got %q\nwant %q", c, got, want)
		}
	}
}

func TestPreTokenize_tokensAreViews(t *testing.T) {
	tok := loadTestTokenizer(t)
	const src = "func Encode(text string) []float32"
	toks := tok.preTokenize(src)
	if len(toks) < 5 {
		t.Fatalf("expected several tokens, got %q", toks)
	}
	for _, tk := range toks {
		if len(tk) == 0 {
			t.Fatal("empty token")
		}
		if !strings.Contains(src, tk) {
			t.Fatalf("token %q is not a substring of the input", tk)
		}
	}
}

func TestEncode_carveOutSlicedMatchesRebuilt(t *testing.T) {
	tok := loadTestTokenizer(t)
	if len(tok.addedKeys) == 0 {
		t.Skip("checkpoint has no added tokens; the carve-out never runs")
	}
	t.Logf("added keys: %q (single first byte: %v)", tok.addedKeys, tok.addedSingle)

	var cases []string
	for _, k := range tok.addedKeys {
		cases = append(cases,
			k, k+k, " "+k+" ", k+"tail", "head"+k, "head"+k+"tail",
			k+" "+k, "a"+k+"b"+k+"c",
			"[", "[[", "[not-a-key]", "["+k, k+"[",
			strings.Repeat(k, 5), strings.Repeat("x"+k, 5),
		)
	}
	cases = append(cases, "", " ", "no keys at all", "brackets [ ] but no key")
	for _, src := range allRepoGoSources(t) {
		cases = append(cases, string(src))
	}

	planted := 0
	for _, c := range cases {
		if !utf8.ValidString(c) {
			t.Fatalf("case %q is not valid UTF-8", c)
		}
		got, want := tok.Encode(c), tok.encodeAddedRebuild(c)
		if !slices.Equal(got, want) {
			t.Fatalf("sliced and rebuilt carve-outs disagree on %q:\n got %v\nwant %v", truncStr(c), got, want)
		}
		for _, k := range tok.addedKeys {
			planted += strings.Count(c, k)
		}
	}
	if planted < 50 {
		t.Fatalf("only %d added-token occurrences across the corpus; the carve-out is barely exercised", planted)
	}
	t.Logf("%d inputs, %d added-token occurrences", len(cases), planted)

	for _, c := range []string{"\xff", "a\xffb", tok.addedKeys[0] + "\xff", "\xff" + tok.addedKeys[0]} {
		if got, want := tok.Encode(c), tok.encodeAddedRebuild(c); !slices.Equal(got, want) {
			t.Fatalf("invalid-UTF-8 input %q did not take the rebuild path:\n got %v\nwant %v", c, got, want)
		}
	}
}

func TestEncode_carveOutPrefilterIsComplete(t *testing.T) {
	tok := loadTestTokenizer(t)
	for _, k := range tok.addedKeys {
		if k == "" {
			continue
		}
		if !tok.addedFirst[k[0]] {
			t.Errorf("key %q begins with %q, which the prefilter does not admit", k, k[0])
		}
		if tok.addedSingle && k[0] != tok.addedOne {
			t.Errorf("addedSingle is set but key %q begins with %q, not %q", k, k[0], tok.addedOne)
		}
	}
	admitted := 0
	for b := range 256 {
		if tok.addedFirst[b] {
			admitted++
		}
	}
	if tok.addedSingle != (admitted == 1) {
		t.Errorf("addedSingle=%v but %d distinct first bytes are admitted", tok.addedSingle, admitted)
	}
}
