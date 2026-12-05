package encoder

import (
	"math"
	"path/filepath"
	"testing"
)

// RoBERTa-family position ids (create_position_ids_from_input_ids): a token whose
// id is the pad id sits at position padding_idx, every other token at
// padding_idx + the count of non-pad tokens up to it. The pad id reaches the model
// on ordinary text: the tokenizer carves the literal "<pad>" out as the pad id.
//
// The expected vectors are transformers output (XLMRobertaModel(add_pooling_layer=
// False), attention_mask all ones, mean-pool + L2) for a checkpoint whose every
// tensor is filled by the closed-form rule in formulaTensor, so the test and the
// Python side build the same weights with no shared file. RobertaModel,
// CamembertModel and Data2VecTextModel give the identical vectors.

// formulaTensor fills a tensor with v[i] = 0.1·sin(0.7·i + seed(name)), seed =
// (sum of the name's bytes) mod 97, plus 1 for a LayerNorm weight.
func formulaTensor(name string, shape ...int) stEntry {
	n := 1
	for _, s := range shape {
		n *= s
	}
	seed := 0
	for i := 0; i < len(name); i++ {
		seed += int(name[i])
	}
	seed %= 97
	v := make([]float32, n)
	for i := range v {
		x := 0.1 * math.Sin(0.7*float64(i)+float64(seed))
		if len(name) >= 16 && name[len(name)-16:] == "LayerNorm.weight" {
			x++
		}
		v[i] = float32(x)
	}
	return stEntry{"F32", shape, ckptF32Bytes(v)}
}

// formulaRobertaFamily writes the formula checkpoint with the given config.json
// model_type and loads it through LoadBERT.
func formulaRobertaFamily(t *testing.T, modelType string) *BERT {
	t.Helper()
	const V, D, I, P = 12, 8, 16, 12
	dir := t.TempDir()
	ckptWriteJSON(t, filepath.Join(dir, "config.json"), map[string]any{
		"model_type": modelType, "vocab_size": V, "hidden_size": D, "num_hidden_layers": 1,
		"num_attention_heads": 2, "intermediate_size": I, "max_position_embeddings": P,
		"type_vocab_size": 1, "layer_norm_eps": 1e-12, "hidden_act": "gelu",
		"pad_token_id": 1, "bos_token_id": 0, "eos_token_id": 2,
	})
	ts := map[string]stEntry{}
	add := func(name string, shape ...int) { ts[name] = formulaTensor(name, shape...) }
	add("embeddings.word_embeddings.weight", V, D)
	add("embeddings.position_embeddings.weight", P, D)
	add("embeddings.token_type_embeddings.weight", 1, D)
	add("embeddings.LayerNorm.weight", D)
	add("embeddings.LayerNorm.bias", D)
	p := "encoder.layer.0."
	for _, n := range []string{"attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"} {
		add(p+n+".weight", D, D)
		add(p+n+".bias", D)
	}
	add(p+"attention.output.LayerNorm.weight", D)
	add(p+"attention.output.LayerNorm.bias", D)
	add(p+"intermediate.dense.weight", I, D)
	add(p+"intermediate.dense.bias", I)
	add(p+"output.dense.weight", D, I)
	add(p+"output.dense.bias", D)
	add(p+"output.LayerNorm.weight", D)
	add(p+"output.LayerNorm.bias", D)
	writeStFile(t, filepath.Join(dir, "model.safetensors"), ts, false)
	b, err := LoadBERT(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = b.Close() })
	return b
}

func cosine64(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
		na += float64(a[i]) * float64(a[i])
		nb += float64(b[i]) * float64(b[i])
	}
	return dot / math.Sqrt(na*nb)
}

// robertaNoPadIDs and robertaNoPadHF: <s> … </s> with no pad id, and transformers' vector for it.
var (
	robertaNoPadIDs = []int32{0, 5, 6, 7, 8, 2}
	robertaNoPadHF  = []float32{-0.0895568, 0.2490587, 0.3909913, 0.3701470, 0.2460019, -0.0331019, -0.4177327, -0.6355730}
)

// TestRoberta_positionIDsSkipPadToken: a pad id inside the sequence takes position
// padding_idx and does not advance the positions of the tokens after it.
func TestRoberta_positionIDsSkipPadToken(t *testing.T) {
	b := formulaRobertaFamily(t, "xlm-roberta")
	if b.posOff != 2 || b.pool != poolMean {
		t.Fatalf("fixture: posOff=%d pool=%q, want 2 / mean", b.posOff, b.pool)
	}
	// Control: no pad id; proves the Go and Python sides built the same checkpoint.
	if d := maxAbsDiff(b.Embed(robertaNoPadIDs), robertaNoPadHF); d > 2e-5 {
		t.Fatalf("control (no pad id) does not match transformers: max|Δ| %.3g (fixture drift)", d)
	}
	padIDs := []int32{0, 5, 6, 1, 7, 8, 2} // what "… <pad> …" tokenizes to
	padHF := []float32{0.0563126, 0.3392857, 0.4010596, 0.3130665, 0.1424718, -0.1486484, -0.4798902, -0.5917478}
	got := b.Embed(padIDs)
	if d := maxAbsDiff(got, padHF); d > 2e-5 {
		t.Errorf("ids %v: max|Δ| %.3g vs transformers (cosine %.4f)\n  got  %v\n  want %v", padIDs, d, cosine64(got, padHF), got, padHF)
	}
}

// TestRoberta_familyModelTypesTakePositionOffset: CamemBERT and Data2VecText are
// RoBERTa's architecture and position rule under other model_type strings; they
// must load with the offset, not read every position embedding two rows early.
func TestRoberta_familyModelTypesTakePositionOffset(t *testing.T) {
	for _, mt := range []string{"roberta", "xlm-roberta", "camembert", "data2vec-text"} {
		b := formulaRobertaFamily(t, mt)
		got := b.Embed(robertaNoPadIDs)
		if d := maxAbsDiff(got, robertaNoPadHF); d > 2e-5 {
			t.Errorf("model_type=%q (posOff=%d): max|Δ| %.3g vs transformers, cosine %.4f", mt, b.posOff, d, cosine64(got, robertaNoPadHF))
		}
	}
	// Break-it-first: plain BERT takes no offset, so the same weights must not match.
	if b := formulaRobertaFamily(t, "bert"); b.posOff != 0 || maxAbsDiff(b.Embed(robertaNoPadIDs), robertaNoPadHF) < 1e-3 {
		t.Errorf("model_type=bert: posOff=%d and the RoBERTa vector matched; the comparison cannot tell offsets apart", b.posOff)
	}
}
