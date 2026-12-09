package tokenizer

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
	"unsafe"
)

// ──────────────────────────────────────────────────────────────────────────────
// Byte-level BPE (GPT-2 / RoBERTa)
// ──────────────────────────────────────────────────────────────────────────────
//
// RoBERTa-family models (granite-embedding-*-english) tokenize with GPT-2's
// byte-level BPE: no normalizer; the text is split by the GPT-2 regex, each
// piece's raw UTF-8 bytes are mapped to a reversible set of printable runes, and
// ranked merges are applied within each piece. Every one of the 256 byte-runes is
// in the vocab, so this model never emits <unk>. Wrapped <s>…</s> by a
// RobertaProcessing post-processor. This reproduces HF `tokenizers` id-for-id.
//
// The one subtlety is the pre-tokenizer. GPT-2's regex is
// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
// with \s the Unicode White_Space set; Go's RE2 has neither the lookahead nor that
// \s, so preTokenize is a hand-written scanner that reproduces the regex's
// leftmost-first matching (see gpt2Piece).

// bytesToUnicode builds GPT-2's byte→rune table. The 188 "printable" bytes map to
// themselves; the other 68 map, in ascending byte order, to U+0100, U+0101, …
// This is a bijection onto a set of printable runes, so merges never straddle a
// UTF-8 boundary and every byte has a vocab symbol.
// resolveUnkID finds the <unk> token id, preferring the added-tokens table over
// the base vocab (an added entry overrides a same-named vocab entry everywhere
// else in this parser, so it does here too). Byte-level BPE never actually emits
// <unk> — every byte is representable — but the id is exposed when the
// checkpoint defines one, and 0 is the documented "absent" value.
func resolveUnkID(added map[string]int32, vocab map[string]int32) int32 {
	if id, ok := added["<unk>"]; ok {
		return id
	}
	if id, ok := vocab["<unk>"]; ok {
		return id
	}
	return 0
}

func bytesToUnicode() [256]rune {
	printable := func(b int) bool {
		return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
	}
	var table [256]rune
	n := 0
	for b := range 256 {
		if printable(b) {
			table[b] = rune(b)
		} else {
			table[b] = rune(256 + n)
			n++
		}
	}
	return table
}

// bpeBackend is the byte-level BPE tokenizer. It plugs into embed.Tokenizer, which
// dispatches to it when tokenizer.json's model.type is "BPE".
type bpeBackend struct {
	byte2rune   [256]rune
	vocab       map[string]int32  // byte-mapped symbol → id
	rank        map[[2]string]int // adjacent-symbol pair → merge priority (lower = earlier)
	addedTokens map[string]int32
	addedKeys   []string              // longest-first carve-out scan order
	addedStrip  map[string]addedStrip // lstrip/rstrip added tokens; nil when none
	addPrefix   bool                  // ByteLevel add_prefix_space: each segment not starting with ' ' gets one
	unkID       int32
	declUnkID   int32 // model.unk_token's id; meaningful only when declUnk
	declUnk     bool  // model.unk_token is set and names a known token
	vocabSize   int
	prefixIDs   []int32 // RobertaProcessing: <s> before the sequence
	suffixIDs   []int32 // ... and </s> after
}

// isGPT2Space reports whether r is in the reference regex's \s: the Unicode
// White_Space property (U+0009..000D, U+0020, U+0085, U+00A0, U+1680,
// U+2000..200A, U+2028, U+2029, U+202F, U+205F, U+3000), which is exactly
// unicode.IsSpace.
func isGPT2Space(r rune) bool { return unicode.IsSpace(r) }

// gpt2Class is the regex class a rune falls in: letter (\p{L}), number (\p{N}),
// whitespace (\s), or other ([^\s\p{L}\p{N}]). An invalid UTF-8 byte decodes to
// U+FFFD and is "other", as it is for the regex.
type gpt2Class uint8

const (
	gpt2Other gpt2Class = iota
	gpt2Letter
	gpt2Number
	gpt2Space
)

func classOf(r rune) gpt2Class {
	switch {
	case unicode.IsLetter(r):
		return gpt2Letter
	case unicode.IsNumber(r):
		return gpt2Number
	case isGPT2Space(r):
		return gpt2Space
	}
	return gpt2Other
}

// gpt2Contractions are the regex's leading alternatives, tried in order.
var gpt2Contractions = [...]string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}

// runEnd returns the end of the maximal run of runes of class c starting at i.
func runEnd(text string, i int, c gpt2Class) int {
	for i < len(text) {
		r, size := utf8.DecodeRuneInString(text[i:])
		if classOf(r) != c {
			break
		}
		i += size
	}
	return i
}

// gpt2Piece returns the end of the regex match that starts at i (i < len(text)),
// trying the alternatives in the regex's order:
//
//   - a contraction ('s 't 're 've 'm 'll 'd);
//   - an optional ASCII space then a run of letters, of numbers, or of other
//     characters (the space is taken only when the run follows it);
//   - \s+(?!\S): a whitespace run that is at the end of the text, or, when a
//     non-space follows, the run minus its last character, so that character
//     starts the next match (a space there becomes the next piece's leading
//     space). A one-character run followed by a non-space falls to \s+ and is
//     its own piece.
func gpt2Piece(text string, i int) int {
	for _, c := range gpt2Contractions {
		if strings.HasPrefix(text[i:], c) {
			return i + len(c)
		}
	}
	j := i
	if text[i] == ' ' {
		j = i + 1
	}
	if j < len(text) {
		r, _ := utf8.DecodeRuneInString(text[j:])
		if c := classOf(r); c != gpt2Space {
			return runEnd(text, j, c)
		}
	}
	// text[i] is whitespace: an ASCII space not followed by a non-space run, or
	// any other \s rune.
	end := runEnd(text, i, gpt2Space)
	if end == len(text) {
		return end
	}
	_, lastSize := utf8.DecodeLastRuneInString(text[i:end])
	if end-lastSize > i {
		return end - lastSize
	}
	return end
}

// preTokenize splits text into GPT-2 pieces (see gpt2Piece).
func (b *bpeBackend) preTokenize(text string) []string {
	var out []string
	for i := 0; i < len(text); {
		end := gpt2Piece(text, i)
		out = append(out, text[i:end])
		i = end
	}
	return out
}

// bpeSpan is a symbol as a [lo,hi) byte range of the byte-mapped piece. Every BPE
// symbol is, by induction, a CONTIGUOUS substring of `mapped`: the initial symbols
// are its runes in order, and a merge joins two adjacent ranges. So the whole merge
// loop runs on offsets — the rank-map keys and the final vocab lookups take free
// sub-slices of `mapped`, and a merge is just span{lo1, hi2} (lens §3.3).
type bpeSpan struct{ lo, hi int }

// bpeScratch is the per-segment scratch bpeInto reuses across a segment's pieces:
// mapped holds the current piece's byte-mapped bytes (so no strings.Builder alloc
// per piece), and cur/nxt are the merge loop's double buffer (so no fresh backing
// per merge round).
type bpeScratch struct {
	mapped   []byte
	cur, nxt []bpeSpan
}

// bpeInto applies the ranked merges to one byte-mapped piece — repeatedly find the
// adjacent symbol pair with the lowest merge rank and merge every occurrence, until
// no adjacent pair is a known merge — and appends the resulting symbol ids to ids.
// Matches GPT-2 bpe() / HF Rust BPE. Bit-identical to the prior string-based bpe
// (same greedy lowest-rank merges, same symbols); the only change is that it works
// on spans, so there is no per-rune string(r), no fresh backing per merge, and no
// a+c concat (lens §3.3: 4.78 M allocs → ~0, 2.83×).
func (b *bpeBackend) bpeInto(mapped string, sc *bpeScratch, ids []int32) []int32 {
	cur := sc.cur[:0]
	for i := 0; i < len(mapped); {
		_, size := utf8.DecodeRuneInString(mapped[i:])
		cur = append(cur, bpeSpan{i, i + size})
		i += size
	}
	nxt := sc.nxt[:0]
	for len(cur) >= 2 {
		bestRank := int(^uint(0) >> 1)
		bestI := -1
		for i := 0; i < len(cur)-1; i++ {
			key := [2]string{mapped[cur[i].lo:cur[i].hi], mapped[cur[i+1].lo:cur[i+1].hi]}
			if r, ok := b.rank[key]; ok && r < bestRank {
				bestRank = r
				bestI = i
			}
		}
		if bestI < 0 {
			break
		}
		aS := mapped[cur[bestI].lo:cur[bestI].hi]
		cS := mapped[cur[bestI+1].lo:cur[bestI+1].hi]
		nxt = nxt[:0]
		for i := 0; i < len(cur); {
			if i < len(cur)-1 && mapped[cur[i].lo:cur[i].hi] == aS && mapped[cur[i+1].lo:cur[i+1].hi] == cS {
				nxt = append(nxt, bpeSpan{cur[i].lo, cur[i+1].hi})
				i += 2
			} else {
				nxt = append(nxt, cur[i])
				i++
			}
		}
		cur, nxt = nxt, cur // swap; nxt is reset to [:0] at the top of the next round
	}
	for _, s := range cur {
		id, ok := b.vocab[mapped[s.lo:s.hi]]
		if !ok {
			id = b.unkID // unreachable: every byte-symbol is in the vocab
		}
		ids = append(ids, id)
	}
	sc.cur, sc.nxt = cur, nxt // retain both grown backings for the next piece
	return ids
}

// encode runs the added-token carve-out, then byte-level BPE over each segment,
// producing the BARE id sequence (no <s>/</s>).
func (b *bpeBackend) encode(text string) []int32 {
	if len(b.addedKeys) == 0 {
		return b.encodeSegment(text)
	}
	return encodeAddedCarve(text, b.addedKeys, b.addedTokens, b.addedStrip, b.encodeSegment)
}

// encodeSegment byte-level-BPE-encodes one carve-out segment. With add_prefix_space
// a non-empty segment that does not start with an ASCII space gets one prepended,
// as HF's ByteLevel pre-tokenizer does per segment.
func (b *bpeBackend) encodeSegment(text string) []int32 {
	if b.addPrefix && text != "" && text[0] != ' ' {
		text = " " + text
	}
	var ids []int32
	var sc bpeScratch // reused across this segment's pieces
	for _, piece := range b.preTokenize(text) {
		m := sc.mapped[:0]
		for i := 0; i < len(piece); i++ { // map each RAW byte to its GPT-2 rune
			m = utf8.AppendRune(m, b.byte2rune[piece[i]])
		}
		sc.mapped = m
		// A string VIEW of the reused buffer: bpeInto only slices it and probes the
		// read-only rank/vocab maps (which never retain a key), and never keeps the
		// string past the call, so reusing m for the next piece is safe.
		mapped := unsafe.String(unsafe.SliceData(m), len(m))
		ids = b.bpeInto(mapped, &sc, ids)
	}
	return ids
}

// encodeWithSpecials wraps encode with the RobertaProcessing specials
// (<s> ++ body ++ </s>), right-truncating body so the total is at most maxLen.
func (b *bpeBackend) encodeWithSpecials(text string, maxLen int) []int32 {
	fixed := len(b.prefixIDs) + len(b.suffixIDs)
	if maxLen < fixed {
		maxLen = fixed
	}
	body := b.encode(text)
	if len(body) > maxLen-fixed {
		body = body[:maxLen-fixed]
	}
	out := make([]int32, 0, len(body)+fixed)
	out = append(out, b.prefixIDs...)
	out = append(out, body...)
	out = append(out, b.suffixIDs...)
	return out
}

// ──────────────────────────────────────────────────────────────────────────────
// tokenizer.json → bpeBackend
// ──────────────────────────────────────────────────────────────────────────────

type bpeJSON struct {
	AddedTokens  []addedTokenJSON `json:"added_tokens"`
	PreTokenizer struct {
		Type           string `json:"type"`
		AddPrefixSpace bool   `json:"add_prefix_space"`
		UseRegex       *bool  `json:"use_regex"`
	} `json:"pre_tokenizer"`
	Model struct {
		Type     string           `json:"type"`
		Vocab    map[string]int32 `json:"vocab"`
		Merges   []string         `json:"merges"`
		UnkToken *string          `json:"unk_token"`
	} `json:"model"`
	PostProcessor struct {
		Type string            `json:"type"`
		Cls  []json.RawMessage `json:"cls"` // ["<s>", 0]
		Sep  []json.RawMessage `json:"sep"` // ["</s>", 2]
	} `json:"post_processor"`
}

// isBPETokenizer reports whether tokenizer.json is a byte-level BPE model.
func isBPETokenizer(model string) bool { return model == "BPE" }

// parseBPETokenizer builds a bpeBackend from tokenizer.json bytes.
func parseBPETokenizer(data []byte) (*bpeBackend, error) {
	var raw bpeJSON
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("parse tokenizer.json (bpe): %w", err)
	}
	if len(raw.Model.Vocab) == 0 {
		return nil, fmt.Errorf("bpe: empty vocab")
	}

	rank := make(map[[2]string]int, len(raw.Model.Merges))
	for i, m := range raw.Model.Merges {
		parts := strings.SplitN(m, " ", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("bpe: merge[%d] %q not a space-joined pair", i, m)
		}
		rank[[2]string{parts[0], parts[1]}] = i
	}

	// preTokenize always applies the GPT-2 split, so a ByteLevel pre-tokenizer
	// that turns it off cannot be reproduced and fails the load.
	pt := raw.PreTokenizer
	if pt.Type == "ByteLevel" && pt.UseRegex != nil && !*pt.UseRegex {
		return nil, fmt.Errorf("bpe: ByteLevel pre_tokenizer with use_regex=false is not supported")
	}
	addPrefix := pt.Type == "ByteLevel" && pt.AddPrefixSpace

	added, addedStrip := addedTokenMaps(raw.AddedTokens)
	addedKeys := sortedAddedKeys(added)

	// RobertaProcessing wraps <s> (cls) ++ body ++ </s> (sep).
	prefixIDs, err := postProcID(raw.PostProcessor.Cls)
	if err != nil {
		return nil, fmt.Errorf("bpe: post_processor cls: %w", err)
	}
	suffixIDs, err := postProcID(raw.PostProcessor.Sep)
	if err != nil {
		return nil, fmt.Errorf("bpe: post_processor sep: %w", err)
	}
	unkID := resolveUnkID(added, raw.Model.Vocab)
	// The declared unknown token, resolved as HF's token_to_id does: added tokens
	// first, then the model vocab.
	var declUnkID int32
	declUnk := false
	if raw.Model.UnkToken != nil {
		if declUnkID, declUnk = added[*raw.Model.UnkToken]; !declUnk {
			declUnkID, declUnk = raw.Model.Vocab[*raw.Model.UnkToken]
		}
	}

	return &bpeBackend{
		byte2rune:   bytesToUnicode(),
		vocab:       raw.Model.Vocab,
		rank:        rank,
		addedTokens: added,
		addedKeys:   addedKeys,
		addedStrip:  addedStrip,
		addPrefix:   addPrefix,
		unkID:       unkID,
		declUnkID:   declUnkID,
		declUnk:     declUnk,
		vocabSize:   len(raw.Model.Vocab),
		prefixIDs:   prefixIDs,
		suffixIDs:   suffixIDs,
	}, nil
}

// postProcID reads a RobertaProcessing ["<literal>", id] pair into a 1-element id
// slice. An absent (nil) pair yields no id (a bare-LM checkpoint with no wrap).
func postProcID(pair []json.RawMessage) ([]int32, error) {
	if len(pair) == 0 {
		return nil, nil
	}
	if len(pair) != 2 {
		return nil, fmt.Errorf("expected [literal, id], got %d elems", len(pair))
	}
	var id int32
	if err := json.Unmarshal(pair[1], &id); err != nil {
		return nil, fmt.Errorf("id: %w", err)
	}
	return []int32{id}, nil
}
