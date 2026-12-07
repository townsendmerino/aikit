// Package splade implements SPLADE learned-sparse query/document expansion over a BERT encoder.
package splade

import (
	"fmt"
	"math"

	"github.com/townsendmerino/aikit/v2/encoder"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/linalg/elem"
	"github.com/townsendmerino/aikit/v2/safetensors"
	"github.com/townsendmerino/aikit/v2/sparse"
)

// SPLADE is a loaded SPLADE model: a BERT encoder plus the BertForMaskedLM head.
type SPLADE struct {
	bert       *encoder.BERT
	transformW []float32 // cls.predictions.transform.dense.weight [hidden, hidden]
	transformB []float32 // [hidden]
	transLNW   []float32 // cls.predictions.transform.LayerNorm.weight [hidden]
	transLNB   []float32
	decoderW   []float32 // cls.predictions.decoder.weight [vocab, hidden] (tied to word emb)
	decoderB   []float32 // cls.predictions.bias [vocab]
	vocab      int
}

// Load loads a BertForMaskedLM SPLADE model (config.json + model.safetensors)
// from dir: the BERT encoder plus the masked-LM head.
func Load(dir string) (*SPLADE, error) {
	b, err := encoder.LoadBERTWithOptions(dir, encoder.LoadOptions{WordEmb: encoder.WordEmbF32})
	if err != nil {
		return nil, err
	}
	D, V := b.HiddenSize(), b.VocabSize()
	s := &SPLADE{bert: b, vocab: V}
	st := b.Safetensors()

	var e error
	get := func(name string, want ...int) []float32 {
		if e != nil {
			return nil
		}
		var v []float32
		v, e = loadF32(st, name, want)
		return v
	}
	s.transformW = get("cls.predictions.transform.dense.weight", D, D)
	s.transformB = get("cls.predictions.transform.dense.bias", D)
	s.transLNW = get("cls.predictions.transform.LayerNorm.weight", D)
	s.transLNB = get("cls.predictions.transform.LayerNorm.bias", D)
	s.decoderB = get("cls.predictions.bias", V)
	if e != nil {
		_ = b.Close() //nolint:errcheck // best-effort cleanup on load error
		return nil, fmt.Errorf("splade: MLM head: %w", e)
	}
	if dw, derr := loadF32(st, "cls.predictions.decoder.weight", []int{V, D}); derr == nil {
		s.decoderW = dw
	} else {
		s.decoderW = b.WordEmbeddings()
	}
	return s, nil
}

// Close releases the underlying BERT's mmap-backed weights. Idempotent.
func (s *SPLADE) Close() error {
	if s.bert == nil {
		return nil
	}
	return s.bert.Close()
}

// Expand runs the SPLADE expansion for text and returns the sparse term-weight
// vector over the model vocabulary (only positive weights — the natural SPLADE
// sparsity). Feed it to sparse.New (documents) or sparse.Index.Query (queries).
func (s *SPLADE) Expand(text string) (sparse.SparseVec, error) {
	if s.bert.Tokenizer() == nil {
		return sparse.SparseVec{}, fmt.Errorf("splade: no tokenizer loaded")
	}
	ids, err := s.bert.Tokenizer().EncodeWithSpecials(text, s.bert.MaxSeq())
	if err != nil {
		return sparse.SparseVec{}, err
	}
	return s.expandIDs(ids), nil
}

func (s *SPLADE) expandIDs(ids []int32) sparse.SparseVec {
	D, V, L := s.bert.HiddenSize(), s.vocab, len(ids)
	h := s.bert.HiddenStates(ids) // [L, D]

	// MLM transform head: t = LayerNorm(gelu(h·Wᵀ + b)).
	t := make([]float32, L*D)
	linalg.MatmulBTInto(t, h, s.transformW, L, D, D)
	addBias(t, s.transformB, L, D)
	gelu(t)
	layerNorm(t, s.transLNW, s.transLNB, L, D, s.bert.LayerNormEps())

	// Vocabulary logits = t · decoderWᵀ + decoderB, max-pooled over the tokens.
	pooled := make([]float32, V)
	spladePoolInto(pooled, t, s.decoderW, s.decoderB, L, D, V)
	log1pPoolInto(pooled)

	var out sparse.SparseVec
	for v, w := range pooled {
		if w > 0 {
			out.Terms = append(out.Terms, uint32(v))
			out.Weights = append(out.Weights, w)
		}
	}
	return out
}

const spladeTileRows = 32

func spladePoolInto(pooled, t, decoderW, decoderB []float32, L, D, V int) {
	logits := make([]float32, min(L, spladeTileRows)*V)
	for r0 := 0; r0 < L; r0 += spladeTileRows {
		n := min(spladeTileRows, L-r0)
		tile := logits[:n*V]
		matmulBTColsInto(t[r0*D:(r0+n)*D], decoderW, tile, n, D, V)
		addBias(tile, decoderB, n, V)
		for i := range n {
			for v, x := range tile[i*V : (i+1)*V] {
				if x > pooled[v] {
					pooled[v] = x
				}
			}
		}
	}
}

func loadF32(st *safetensors.SafetensorsFile, name string, want []int) ([]float32, error) {
	return st.TensorF32(name, want...)
}

func addBias(x, b []float32, rows, cols int) {
	for r := range rows {
		row := x[r*cols : (r+1)*cols]
		for c, bv := range b {
			row[c] += bv
		}
	}
}

func gelu(x []float32) {
	const chunk = 1024
	for lo := 0; lo < len(x); lo += chunk {
		hi := min(lo+chunk, len(x))
		elem.GELUContractInto(x[lo:hi], x[lo:hi])
	}
}

func layerNorm(x, w, b []float32, rows, D int, eps float64) {
	for r := range rows {
		row := x[r*D : (r+1)*D]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= float64(D)
		var variance float64
		for _, v := range row {
			d := float64(v) - mean
			variance += d * d
		}
		variance /= float64(D)
		invStd := 1.0 / math.Sqrt(variance+eps)
		for c, v := range row {
			row[c] = float32(((float64(v)-mean)*invStd)*float64(w[c]) + float64(b[c]))
		}
	}
}

func matmulBTColsInto(a, b, dst []float32, M, K, N int) {
	linalg.MatmulBT(a, b, dst, M, K, N)
}
