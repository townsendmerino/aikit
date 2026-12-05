package encoder

import (
	"encoding/binary"
	"encoding/json"
	"maps"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Synthetic on-disk checkpoints (weights + a WordPiece tokenizer.json) so the
// exported, tokenizer-backed entry points (Load, LoadQ8, LoadBERT, LoadGTE,
// LoadCrossEncoder, LoadSPLADE) can run on a host with no model fixtures under
// testdata/.

// ckptVocab is the synthetic WordPiece vocabulary: specials, the 26 letters as whole
// words and as "##" continuations (so every lowercase ASCII word tokenizes, one
// token per letter), and a few punctuation marks.
func ckptVocab() (vocab map[string]int32, size int) {
	vocab = map[string]int32{"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4}
	next := int32(5)
	for c := 'a'; c <= 'z'; c++ {
		vocab[string(c)] = next
		next++
	}
	for c := 'a'; c <= 'z'; c++ {
		vocab["##"+string(c)] = next
		next++
	}
	for _, p := range []string{":", ".", ",", "?"} {
		vocab[p] = next
		next++
	}
	return vocab, int(next)
}

func ckptWriteTokenizer(t testing.TB, dir string) int {
	t.Helper()
	vocab, size := ckptVocab()
	tok := map[string]any{
		"added_tokens": []map[string]any{
			{"id": 0, "content": "[PAD]", "special": true},
			{"id": 1, "content": "[UNK]", "special": true},
			{"id": 2, "content": "[CLS]", "special": true},
			{"id": 3, "content": "[SEP]", "special": true},
			{"id": 4, "content": "[MASK]", "special": true},
		},
		"normalizer":    map[string]any{"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": nil, "lowercase": true},
		"pre_tokenizer": map[string]any{"type": "BertPreTokenizer"},
		"model":         map[string]any{"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100, "vocab": vocab},
	}
	b, err := json.Marshal(tok)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	return size
}

func ckptF32Bytes(v []float32) []byte {
	out := make([]byte, 4*len(v))
	for i, f := range v {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(f))
	}
	return out
}

// ckptTensors accumulates seeded F32 tensors for a synthetic checkpoint.
type ckptTensors struct {
	rng *rand.Rand
	ts  map[string]stEntry
}

func newCkptTensors(seed int64) *ckptTensors {
	return &ckptTensors{rng: rand.New(rand.NewSource(seed)), ts: map[string]stEntry{}}
}

func (b *ckptTensors) add(name string, shape ...int) {
	n := 1
	for _, s := range shape {
		n *= s
	}
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(b.rng.NormFloat64()) * 0.1
	}
	if strings.HasSuffix(name, "LayerNorm.weight") || strings.HasSuffix(name, "ln.weight") ||
		strings.HasSuffix(name, "norm1.weight") || strings.HasSuffix(name, "norm2.weight") {
		for i := range v {
			v[i] += 1
		}
	}
	b.ts[name] = stEntry{"F32", shape, ckptF32Bytes(v)}
}

func ckptWriteJSON(t testing.TB, path string, v any) {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
}

// ckptNomicDir writes a synthetic CodeRankEmbed/NomicBert checkpoint (SwiGLU, no
// biases) plus the tokenizer. cfgOverride entries replace/add config.json keys.
func ckptNomicDir(t *testing.T, D, heads, I, layers int, cfgOverride map[string]any, withTokenizer bool) string {
	t.Helper()
	dir := t.TempDir()
	_, V := ckptVocab()
	if withTokenizer {
		ckptWriteTokenizer(t, dir)
	}
	cfg := map[string]any{
		"vocab_size": V, "n_embd": D, "n_layer": layers, "n_head": heads, "n_inner": I,
		"type_vocab_size": 2, "rotary_emb_base": 1000.0, "rotary_emb_fraction": 1.0,
		"layer_norm_epsilon": 1e-12, "activation_function": "swiglu", "scale_attn_weights": true,
	}
	maps.Copy(cfg, cfgOverride)
	ckptWriteJSON(t, filepath.Join(dir, "config.json"), cfg)
	ts := newCkptTensors(int64(D*1000 + I))
	ts.add("embeddings.word_embeddings.weight", V, D)
	ts.add("embeddings.token_type_embeddings.weight", 2, D)
	ts.add("emb_ln.weight", D)
	ts.add("emb_ln.bias", D)
	for i := 0; i < max(layers, 0); i++ {
		p := "encoder.layers." + itoa(i) + "."
		ts.add(p+"attn.Wqkv.weight", 3*D, D)
		ts.add(p+"attn.out_proj.weight", D, D)
		ts.add(p+"norm1.weight", D)
		ts.add(p+"norm1.bias", D)
		ts.add(p+"mlp.fc11.weight", I, D)
		ts.add(p+"mlp.fc12.weight", I, D)
		ts.add(p+"mlp.fc2.weight", D, I)
		ts.add(p+"norm2.weight", D)
		ts.add(p+"norm2.bias", D)
	}
	writeStFile(t, filepath.Join(dir, "model.safetensors"), ts.ts, false)
	return dir
}

// ckptBERTOpts selects the optional heads/files of a synthetic BERT checkpoint.
type ckptBERTOpts struct {
	D, heads, I, layers, maxPos int
	cfgOverride                 map[string]any
	tokenizer                   bool
	crossEncoder                bool // + bert.pooler.dense.*, classifier.*
	labels                      int
	splade                      bool // + cls.predictions.*
	maxSeqLength                int  // sentence_bert_config.json max_seq_length when > 0
}

func ckptBERTDir(t *testing.T, o ckptBERTOpts) string {
	t.Helper()
	dir := t.TempDir()
	_, V := ckptVocab()
	if o.tokenizer {
		ckptWriteTokenizer(t, dir)
	}
	D, I := o.D, o.I
	cfg := map[string]any{
		"vocab_size": V, "hidden_size": D, "num_hidden_layers": o.layers, "num_attention_heads": o.heads,
		"intermediate_size": I, "max_position_embeddings": o.maxPos, "type_vocab_size": 2,
		"layer_norm_eps": 1e-12, "hidden_act": "gelu", "model_type": "bert",
	}
	maps.Copy(cfg, o.cfgOverride)
	ckptWriteJSON(t, filepath.Join(dir, "config.json"), cfg)
	if o.maxSeqLength > 0 {
		ckptWriteJSON(t, filepath.Join(dir, "sentence_bert_config.json"), map[string]any{"max_seq_length": o.maxSeqLength})
	}
	ts := newCkptTensors(int64(D*1000 + I + 7))
	pfx := ""
	if o.crossEncoder || o.splade {
		pfx = "bert." // BertForSequenceClassification / BertForMaskedLM tensor names
	}
	ts.add(pfx+"embeddings.word_embeddings.weight", V, D)
	ts.add(pfx+"embeddings.position_embeddings.weight", o.maxPos, D)
	ts.add(pfx+"embeddings.token_type_embeddings.weight", 2, D)
	ts.add(pfx+"embeddings.LayerNorm.weight", D)
	ts.add(pfx+"embeddings.LayerNorm.bias", D)
	for i := 0; i < max(o.layers, 0); i++ {
		p := pfx + "encoder.layer." + itoa(i) + "."
		for _, n := range []string{"attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"} {
			ts.add(p+n+".weight", D, D)
			ts.add(p+n+".bias", D)
		}
		ts.add(p+"attention.output.LayerNorm.weight", D)
		ts.add(p+"attention.output.LayerNorm.bias", D)
		ts.add(p+"intermediate.dense.weight", I, D)
		ts.add(p+"intermediate.dense.bias", I)
		ts.add(p+"output.dense.weight", D, I)
		ts.add(p+"output.dense.bias", D)
		ts.add(p+"output.LayerNorm.weight", D)
		ts.add(p+"output.LayerNorm.bias", D)
	}
	if o.crossEncoder {
		labels := max(o.labels, 1)
		ts.add("bert.pooler.dense.weight", D, D)
		ts.add("bert.pooler.dense.bias", D)
		ts.add("classifier.weight", labels, D)
		ts.add("classifier.bias", labels)
	}
	if o.splade {
		ts.add("cls.predictions.transform.dense.weight", D, D)
		ts.add("cls.predictions.transform.dense.bias", D)
		ts.add("cls.predictions.transform.LayerNorm.weight", D)
		ts.add("cls.predictions.transform.LayerNorm.bias", D)
		ts.add("cls.predictions.bias", V)
	}
	writeStFile(t, filepath.Join(dir, "model.safetensors"), ts.ts, false)
	return dir
}

// maxAbsDiff is the largest elementwise |a[i]-b[i]| (+Inf on a length mismatch,
// NaN if any difference is NaN).
func maxAbsDiff(a, b []float32) float64 {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	m := 0.0
	for i := range a {
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if math.IsNaN(d) {
			return math.NaN()
		}
		if d > m {
			m = d
		}
	}
	return m
}

// mustNotPanic runs fn and fails the test (without aborting it) if fn panics.
func mustNotPanic(t *testing.T, what string, fn func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: PANIC: %v", what, r)
		}
	}()
	fn()
}
