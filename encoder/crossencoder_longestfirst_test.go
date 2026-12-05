package encoder

import (
	"fmt"
	"strings"
	"testing"
)

// TestCrossEncoder_longestFirstOddBudget: HF tokenizers' LongestFirst, when both
// sides exceed half of an odd budget, gives the side that was shorter (the query
// on a tie) floor(budget/2) and the other the ceiling. Every 512-position BERT
// cross-encoder has an odd budget (509). Expected values are HF tokenizers
// (enable_truncation(max_length=N, strategy="longest_first"); encode(q, d)) over
// the vocabulary ckptVocab builds, with a "[CLS] $A [SEP] $B:1 [SEP]:1" template.
func TestCrossEncoder_longestFirstOddBudget(t *testing.T) {
	// max_length 12 → budget 9.
	dir := ckptBERTDir(t, ckptBERTOpts{D: 8, heads: 2, I: 8, layers: 1, maxPos: 12, tokenizer: true, crossEncoder: true})
	ce, err := LoadCrossEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer ce.Close()
	ids, segs := ce.pairIDs("a b c d e f", "n o p q r s t")
	hfIDs := []int32{2, 5, 6, 7, 8, 3, 18, 19, 20, 21, 22, 3}
	hfSegs := []int32{0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1}
	if fmt.Sprint(ids) != fmt.Sprint(hfIDs) || fmt.Sprint(segs) != fmt.Sprint(hfSegs) {
		t.Errorf("max_length=12, q=6 d=7 tokens:\n  ids  %v, HF %v\n  segs %v, HF %v", ids, hfIDs, segs, hfSegs)
	}

	// max_length 512 → budget 509.
	dir = ckptBERTDir(t, ckptBERTOpts{D: 8, heads: 2, I: 8, layers: 1, maxPos: 512, tokenizer: true, crossEncoder: true})
	ce2, err := LoadCrossEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer ce2.Close()
	kept := func(q, d string) (kq, kd int) {
		ids, segs := ce2.pairIDs(q, d)
		for i, id := range ids {
			if id == 2 || id == 3 {
				continue
			}
			if segs[i] == 0 {
				kq++
			} else {
				kd++
			}
		}
		return kq, kd
	}
	words := func(w string, n int) string { return strings.TrimSpace(strings.Repeat(w+" ", n)) }
	for _, c := range []struct{ nq, nd, wq, wd int }{
		{300, 400, 254, 255}, // HF: the longer document keeps the spare token
		{400, 300, 255, 254}, // ... and the longer query does
		{300, 300, 254, 255}, // a tie: the query keeps the floor
		{100, 600, 100, 409}, // only the longer side gives
	} {
		if kq, kd := kept(words("a", c.nq), words("b", c.nd)); kq != c.wq || kd != c.wd {
			t.Errorf("max_length=512, q=%d d=%d tokens: kept %d/%d, HF longest_first keeps %d/%d", c.nq, c.nd, kq, kd, c.wq, c.wd)
		}
	}
}
