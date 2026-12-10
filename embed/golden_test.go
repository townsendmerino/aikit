package embed

import (
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Golden test against ken_golden.json (produced by pin_inference.py).
// Two phases:
//
//  1. Tokenizer parity: for every case, our tokenizer must produce
//     byte-equal token IDs to the Python reference.
//
//  2. Embedding parity: for every case, our StaticModel.Encode must
//     produce a vector with cosine ≥ 1 - cosineTolerance vs the Python
//     reference's ground truth.
//
// The test skips itself if testdata/model/ is absent (the Hugging Face
// snapshot of minishlab/potion-code-16M is not committed; see
// testdata/README.md).

const cosineTolerance = 1e-5

type goldenFixture struct {
	ModelID           string       `json:"model_id"`
	VocabSize         int          `json:"vocab_size"`
	EmbeddingDim      int          `json:"embedding_dim"`
	MappingIsIdentity bool         `json:"mapping_is_identity"`
	UnkTokenID        *int32       `json:"unk_token_id"`
	MatchThreshold    float64      `json:"match_threshold"`
	Cases             []goldenCase `json:"cases"`
}

type goldenCase struct {
	Text            string    `json:"text"`
	Error           string    `json:"error,omitempty"`
	Note            string    `json:"note,omitempty"`
	Tokens          []string  `json:"tokens,omitempty"`
	IDs             []int64   `json:"ids,omitempty"`
	WeightsPerToken []float64 `json:"weights_per_token,omitempty"`
	GroundTruth     []float64 `json:"ground_truth,omitempty"`
	// PooledIDs is IDs without the unknown token, what the reference pools.
	// GroundTruthIsZero is set when every token was unknown and the reference
	// returned the zero vector.
	PooledIDs         []int64 `json:"pooled_ids,omitempty"`
	GroundTruthIsZero bool    `json:"ground_truth_is_zero,omitempty"`
}

func loadGolden(t *testing.T) goldenFixture {
	t.Helper()
	path := filepath.Join("..", "testdata", "golden.json")
	data, err := os.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			t.Skip("testdata/golden.json not present; run pin_inference.py and copy ken_golden.json")
		}
		t.Fatalf("read golden.json: %v", err)
	}
	var fx goldenFixture
	if err := json.Unmarshal(data, &fx); err != nil {
		t.Fatalf("parse golden.json: %v", err)
	}
	return fx
}

func loadGoldenModel(t *testing.T) *StaticModel {
	t.Helper()
	modelDir := filepath.Join("..", "testdata", "model")
	if _, err := os.Stat(filepath.Join(modelDir, "model.safetensors")); err != nil {
		t.Skip("testdata/model/ not present; see testdata/README.md")
	}
	m, err := Load(modelDir)
	if err != nil {
		t.Fatalf("Load(%q): %v", modelDir, err)
	}
	return m
}

func cosine(a []float32, b []float64) float64 {
	if len(a) != len(b) {
		panic("cosine: length mismatch")
	}
	var dot, sa, sb float64
	for i := range a {
		ai := float64(a[i])
		bi := b[i]
		dot += ai * bi
		sa += ai * ai
		sb += bi * bi
	}
	if sa == 0 || sb == 0 {
		return 0
	}
	return dot / (math.Sqrt(sa) * math.Sqrt(sb))
}

func TestGolden_TokenIDs(t *testing.T) {
	fx := loadGolden(t)
	m := loadGoldenModel(t)
	tok := m.Tokenizer()

	for _, c := range fx.Cases {
		if c.Error != "" || c.Note != "" {
			// Skip cases the Python reference flagged as exceptional.
			continue
		}
		t.Run(c.Text, func(t *testing.T) {
			gotIDs := tok.Encode(c.Text)
			if len(gotIDs) != len(c.IDs) {
				t.Errorf("text=%q: got %d ids %v, want %d ids %v",
					c.Text, len(gotIDs), gotIDs, len(c.IDs), c.IDs)
				return
			}
			for i := range gotIDs {
				if int64(gotIDs[i]) != c.IDs[i] {
					t.Errorf("text=%q: id[%d] = %d, want %d (tokens=%v full=%v)",
						c.Text, i, gotIDs[i], c.IDs[i], c.Tokens, gotIDs)
					return
				}
			}
		})
	}
}

func TestGolden_EmbeddingCosine(t *testing.T) {
	fx := loadGolden(t)
	m := loadGoldenModel(t)

	for _, c := range fx.Cases {
		if c.Error != "" || c.Note != "" || c.GroundTruth == nil {
			continue
		}
		t.Run(c.Text, func(t *testing.T) {
			got := m.Encode(c.Text)
			if len(got) != len(c.GroundTruth) {
				t.Fatalf("text=%q: dim mismatch got=%d want=%d",
					c.Text, len(got), len(c.GroundTruth))
			}
			cos := cosine(got, c.GroundTruth)
			if cos < 1-cosineTolerance {
				t.Errorf("text=%q: cosine = %.10f (want ≥ %.10f)",
					c.Text, cos, 1-cosineTolerance)
			}
		})
	}
}

// The unknown-token id the Go tokenizer reports is the one the reference removes
// before pooling.
func TestGolden_UnknownTokenID(t *testing.T) {
	fx := loadGolden(t)
	m := loadGoldenModel(t)
	if fx.UnkTokenID == nil {
		t.Fatal("golden.json has no unk_token_id; regenerate it with pin_inference.py")
	}
	if id, ok := m.Tokenizer().UnknownID(); !ok || id != *fx.UnkTokenID {
		t.Errorf("UnknownID() = %d, %v, want %d, true", id, ok, *fx.UnkTokenID)
	}
}

// Texts with unknown tokens among known ones match the reference's single-text
// encode, and texts made only of unknown tokens are the zero vector, as the
// reference returns. The counts keep the fixture from losing these cases.
func TestGolden_UnknownTokens(t *testing.T) {
	fx := loadGolden(t)
	m := loadGoldenModel(t)
	mixed, allUnknown := 0, 0
	for _, c := range fx.Cases {
		switch {
		case c.GroundTruthIsZero:
			allUnknown++
			got := m.Encode(c.Text)
			if len(got) != m.Dim() {
				t.Fatalf("text=%q: dim %d, want %d", c.Text, len(got), m.Dim())
			}
			for i, x := range got {
				if x != 0 || math.IsNaN(float64(x)) {
					t.Errorf("text=%q: v[%d] = %v, want the zero vector", c.Text, i, x)
					break
				}
			}
		case c.GroundTruth != nil && len(c.PooledIDs) > 0 && len(c.PooledIDs) < len(c.IDs):
			mixed++
			if cos := cosine(m.Encode(c.Text), c.GroundTruth); cos < 1-cosineTolerance {
				t.Errorf("text=%q: cosine = %.10f (want ≥ %.10f)", c.Text, cos, 1-cosineTolerance)
			}
		}
	}
	if mixed < 2 || allUnknown < 2 {
		t.Errorf("golden.json has %d mixed and %d all-unknown cases, want at least 2 of each", mixed, allUnknown)
	}
}

func TestGolden_EmptyInput(t *testing.T) {
	m := loadGoldenModel(t)
	v := m.Encode("")
	if len(v) != m.Dim() {
		t.Fatalf("empty input: got dim %d, want %d", len(v), m.Dim())
	}
	for i, x := range v {
		if x != 0 {
			t.Errorf("empty input: v[%d] = %v, want 0 (degenerate ⇒ zero vector)", i, x)
		}
	}
}

func TestGolden_AllUNK_LongWord(t *testing.T) {
	m := loadGoldenModel(t)
	// 200 chars exceeds max_input_chars_per_word=100 → single UNK
	var long strings.Builder
	for range 200 {
		long.WriteString("x")
	}
	v := m.Encode(long.String())
	// The Python reference produces NaN here. Ken's contract is: return zero vector.
	for i, x := range v {
		if math.IsNaN(float64(x)) {
			t.Errorf("long-word input: v[%d] is NaN; ken should return zero vector", i)
		}
	}
}
