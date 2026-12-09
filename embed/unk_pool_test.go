package embed

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"strings"
	"testing"
	"testing/fstest"
)

// Unknown tokens are left out of pooling, as Model2Vec's StaticModel.tokenize
// removes them. The models here are built in memory, so these tests run without
// a snapshot; the golden-model tests at the end skip without testdata/model.

// tinyVocab is the five-token vocabulary of the in-memory models: ids 0..4.
var tinyVocab = []string{"[PAD]", "[UNK]", "hello", "world", "foo"}

// tinyRows is the 5×3 embedding table. The [UNK] row (id 1) is large and points
// away from the others, so pooling it moves the result far past any tolerance.
var tinyRows = [][3]float32{
	{0, 0, 0},
	{900, -700, 500},
	{1, 2, 3},
	{4, -1, 0.5},
	{0.25, 8, -2},
}

// tinyMapping and tinyWeights are the optional tensors of the quantized format.
// The mapping swaps rows 2 and 3 so a test can tell mapped from direct indexing,
// and the [UNK] weight is not zero, so only dropping the id removes it.
var (
	tinyMapping = []int64{0, 1, 3, 2, 4}
	tinyWeights = []float64{0, 0.5, 2, 1, 3}
)

// tinySafetensors serializes the embedding table, with mapping and weights when
// tables is set.
func tinySafetensors(t *testing.T, tables bool) []byte {
	t.Helper()
	type entry struct {
		DType   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	var data bytes.Buffer
	header := map[string]entry{}
	add := func(name, dtype string, shape []int, v any) {
		start := data.Len()
		if err := binary.Write(&data, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
		header[name] = entry{dtype, shape, [2]int{start, data.Len()}}
	}
	add("embeddings", "F32", []int{len(tinyRows), 3}, tinyRows)
	if tables {
		add("mapping", "I64", []int{len(tinyMapping)}, tinyMapping)
		add("weights", "F64", []int{len(tinyWeights)}, tinyWeights)
	}
	hj, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	for len(hj)%8 != 0 {
		hj = append(hj, ' ')
	}
	var out bytes.Buffer
	if err := binary.Write(&out, binary.LittleEndian, uint64(len(hj))); err != nil {
		t.Fatal(err)
	}
	out.Write(hj)
	out.Write(data.Bytes())
	return out.Bytes()
}

// tinyWordPieceJSON is a WordPiece tokenizer.json over tinyVocab whose unknown
// token is [UNK].
func tinyWordPieceJSON(t *testing.T) []byte {
	t.Helper()
	vocab := map[string]int{}
	for i, tok := range tinyVocab {
		vocab[tok] = i
	}
	data, err := json.Marshal(map[string]any{
		"added_tokens": []map[string]any{
			{"id": 0, "content": "[PAD]", "special": true},
			{"id": 1, "content": "[UNK]", "special": true},
		},
		"normalizer":    map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "lowercase": true},
		"pre_tokenizer": map[string]any{"type": "BertPreTokenizer"},
		"model": map[string]any{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
			"max_input_chars_per_word": 100, "vocab": vocab},
	})
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// tinyBPEJSON is a byte-level BPE tokenizer.json with vocab <unk>=1, a=2, b=3
// (ids that line up with tinyRows) and "<unk>" as an added token, so the literal
// text "<unk>" encodes to id 1. unkToken is the model's unk_token; nil writes
// null, a tokenizer that declares no unknown token.
func tinyBPEJSON(t *testing.T, unkToken *string) []byte {
	t.Helper()
	data, err := json.Marshal(map[string]any{
		"added_tokens":  []map[string]any{{"id": 1, "content": "<unk>", "special": true}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
		"model": map[string]any{"type": "BPE", "unk_token": unkToken, "merges": []string{},
			"vocab": map[string]int{"<pad>": 0, "<unk>": 1, "a": 2, "b": 3, "c": 4}},
	})
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func loadTiny(t *testing.T, tokJSON []byte, tables, normalize bool) *StaticModel {
	t.Helper()
	cfg := `{"normalize": false}`
	if normalize {
		cfg = `{"normalize": true}`
	}
	m, err := LoadFromFS(fstest.MapFS{
		"tokenizer.json":    {Data: tokJSON},
		"config.json":       {Data: []byte(cfg)},
		"model.safetensors": {Data: tinySafetensors(t, tables)},
	}, ".")
	if err != nil {
		t.Fatalf("LoadFromFS: %v", err)
	}
	return m
}

func wantIDs(t *testing.T, m *StaticModel, text string, want ...int32) {
	t.Helper()
	got := m.Tokenizer().Encode(text)
	if len(got) != len(want) {
		t.Fatalf("tokenize(%q) = %v, want %v", text, got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("tokenize(%q) = %v, want %v", text, got, want)
		}
	}
}

func bitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func isZero(v []float32) bool {
	for _, x := range v {
		if x != 0 || math.IsNaN(float64(x)) {
			return false
		}
	}
	return true
}

// encodeEveryPath returns Encode(text) after checking that EncodeBatch, serial
// and fanned out, gives the same bits for it.
func encodeEveryPath(t *testing.T, m *StaticModel, text string) []float32 {
	t.Helper()
	one := m.Encode(text)
	for _, conc := range []int{1, 3} {
		batch := m.EncodeBatch([]string{"hello", text, "world", text}, conc)
		if !bitsEqual(batch[1], one) || !bitsEqual(batch[3], one) {
			t.Fatalf("EncodeBatch(concurrency=%d) differs from Encode for %q: %v, %v vs %v", conc, text, batch[1], batch[3], one)
		}
	}
	return one
}

// A model with no mapping and no weights tensor (plain mean over directly
// indexed rows): [UNK] adds nothing to the mean, and an all-[UNK] text is the
// zero vector.
func TestEncode_unknownTokenNotPooled_weightless(t *testing.T) {
	for _, normalize := range []bool{false, true} {
		m := loadTiny(t, tinyWordPieceJSON(t), false, normalize)
		if m.mapping != nil || m.weights != nil {
			t.Fatal("the weightless model loaded a mapping or weights tensor")
		}
		wantIDs(t, m, "hello zzz world", 2, 1, 3)
		wantIDs(t, m, "zzz qqq", 1, 1)

		clean := encodeEveryPath(t, m, "hello world")
		for _, text := range []string{"hello zzz world", "zzz hello world", "hello world zzz", "zzz hello zzz zzz world zzz"} {
			if got := encodeEveryPath(t, m, text); !bitsEqual(got, clean) {
				t.Errorf("normalize=%v: Encode(%q) = %v, want Encode(\"hello world\") = %v", normalize, text, got, clean)
			}
		}
		if !normalize {
			// The mean of rows 2 and 3, exact in float32.
			if want := []float32{2.5, 0.5, 1.75}; !bitsEqual(clean, want) {
				t.Errorf("Encode(\"hello world\") = %v, want %v", clean, want)
			}
		}
		for _, text := range []string{"zzz", "zzz qqq", "🙂"} {
			if got := encodeEveryPath(t, m, text); !isZero(got) || len(got) != 3 {
				t.Errorf("normalize=%v: Encode(%q) = %v, want the zero vector", normalize, text, got)
			}
		}
	}
}

// A model with mapping and weights tensors, where weights[UNK] is not zero:
// [UNK] adds nothing to the weighted sum or to the weight sum.
func TestEncode_unknownTokenNotPooled_mappedWeighted(t *testing.T) {
	for _, normalize := range []bool{false, true} {
		m := loadTiny(t, tinyWordPieceJSON(t), true, normalize)
		if m.mapping == nil || m.weights == nil {
			t.Fatal("the quantized-format model did not load mapping and weights")
		}
		wantIDs(t, m, "hello zzz world", 2, 1, 3)

		clean := encodeEveryPath(t, m, "hello world")
		if got := encodeEveryPath(t, m, "hello zzz world"); !bitsEqual(got, clean) {
			t.Errorf("normalize=%v: Encode(\"hello zzz world\") = %v, want Encode(\"hello world\") = %v", normalize, got, clean)
		}
		if !normalize {
			// (2·row[mapping[2]] + 1·row[mapping[3]]) / 3, rows 3 and 2.
			want := make([]float32, 3)
			for j := range want {
				want[j] = float32((2*float64(tinyRows[3][j]) + float64(tinyRows[2][j])) / 3)
			}
			if !bitsEqual(clean, want) {
				t.Errorf("Encode(\"hello world\") = %v, want %v", clean, want)
			}
		}
		if got := encodeEveryPath(t, m, "zzz qqq"); !isZero(got) {
			t.Errorf("normalize=%v: Encode(\"zzz qqq\") = %v, want the zero vector", normalize, got)
		}
	}
}

// The id comes from the tokenizer's declaration. The same BPE vocabulary pools
// the literal "<unk>" token when model.unk_token is null and leaves it out when
// model.unk_token names it.
func TestEncode_unknownTokenFromTokenizerDeclaration(t *testing.T) {
	unk := "<unk>"
	declared := loadTiny(t, tinyBPEJSON(t, &unk), false, false)
	undeclared := loadTiny(t, tinyBPEJSON(t, nil), false, false)
	for _, m := range []*StaticModel{declared, undeclared} {
		wantIDs(t, m, "a<unk>b", 2, 1, 3)
	}
	if id, ok := declared.Tokenizer().UnknownID(); !ok || id != 1 {
		t.Fatalf("declared: UnknownID() = %d, %v, want 1, true", id, ok)
	}
	if _, ok := undeclared.Tokenizer().UnknownID(); ok {
		t.Fatal("undeclared: UnknownID() reports an unknown token")
	}

	if got, want := encodeEveryPath(t, declared, "a<unk>b"), encodeEveryPath(t, declared, "ab"); !bitsEqual(got, want) {
		t.Errorf("declared unk_token: Encode(\"a<unk>b\") = %v, want Encode(\"ab\") = %v", got, want)
	}
	if got := encodeEveryPath(t, declared, "<unk>"); !isZero(got) {
		t.Errorf("declared unk_token: Encode(\"<unk>\") = %v, want the zero vector", got)
	}

	// No declared unknown token: nothing is dropped, so row 1 is in the mean.
	want := make([]float32, 3)
	for j := range want {
		want[j] = float32((float64(tinyRows[2][j]) + float64(tinyRows[1][j]) + float64(tinyRows[3][j])) / 3)
	}
	if got := encodeEveryPath(t, undeclared, "a<unk>b"); !bitsEqual(got, want) {
		t.Errorf("null unk_token: Encode(\"a<unk>b\") = %v, want the mean of rows 2, 1, 3 = %v", got, want)
	}
}

// The shipped model: a text made only of unknown tokens is the zero vector on
// every encode path. weights[UNK] is not zero in that model, so a weight-sum
// test alone does not give this.
func TestGolden_AllUnknown_zeroVector(t *testing.T) {
	m := loadGoldenModel(t)
	unk, ok := m.Tokenizer().UnknownID()
	if !ok {
		t.Fatal("the golden model's tokenizer declares no unknown token")
	}
	if m.weights == nil || m.weights[unk] == 0 {
		t.Fatalf("weights[UNK] is absent or zero; this test needs it non-zero")
	}
	for _, text := range []string{"🙂", "🙂 🙂 🙂", strings.Repeat("x", 200)} {
		for _, id := range m.Tokenizer().Encode(text) {
			if id != unk {
				t.Fatalf("tokenize(%q) has id %d, want only [UNK] (%d)", text, id, unk)
			}
		}
		if got := encodeEveryPath(t, m, text); !isZero(got) || len(got) != m.Dim() {
			t.Errorf("Encode(%q) is not the zero vector", text)
		}
	}
}

// The shipped model: adding unknown tokens to a text leaves its vector bit-identical.
func TestGolden_UnknownAmongKnown_unchanged(t *testing.T) {
	m := loadGoldenModel(t)
	unk, _ := m.Tokenizer().UnknownID()
	has := func(text string) bool {
		for _, id := range m.Tokenizer().Encode(text) {
			if id == unk {
				return true
			}
		}
		return false
	}
	for _, pair := range [][2]string{
		{"hello 🙂 world", "hello world"},
		{"def f(): return '🙂'", "def f(): return ''"},
	} {
		if !has(pair[0]) || has(pair[1]) {
			t.Fatalf("pair %q: want [UNK] in the first text only", pair)
		}
		if got, want := encodeEveryPath(t, m, pair[0]), encodeEveryPath(t, m, pair[1]); !bitsEqual(got, want) {
			t.Errorf("Encode(%q) differs from Encode(%q)", pair[0], pair[1])
		}
	}
}
