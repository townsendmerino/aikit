package fuse

import (
	"math"
	"slices"
)

// Scored is one ranked item with its raw score — the input to RSF, which fuses by
// score magnitude rather than rank alone. The score-aware counterpart of the bare
// key that RRF consumes.
type Scored[K comparable] struct {
	Key   K
	Score float64
}

// RSF fuses rankings by Relative Score Fusion: each ranking's raw scores are
// min-max normalized to [0,1] independently, then summed per item. Equivalent to
// RSFWeighted with every weight 1.
//
// Where RRF uses only rank order, RSF preserves how MUCH better one hit is than
// the next within a list — so a dense ranking with one dominant cosine match and
// a long flat tail fuses differently than under RRF. Use RSF when the per-ranking
// scores are meaningfully calibrated (e.g. cosine similarities, BM25 within one
// corpus); use RRF when the score scales are incomparable or noisy and only order
// is trustworthy. Normalization is per-ranking, so the two lists' raw scales need
// not match — only their within-list spreads.
//
// Returns items by descending fused score, ties broken by first-appearance order
// across the rankings (deterministic). An item absent from a ranking contributes
// 0 from it. A ranking whose scores are all equal (or has one item) normalizes
// every member to 1.0 — it carries order but no within-list signal. A NaN score
// takes no part in its ranking's min-max and contributes 0 from that ranking, the
// same as an absent item, so it cannot disturb the order of the others.
//
// Like RRF, cost is O(shortlist), not O(corpus) — it touches only the ranked lists
// passed in. Fusion is rarely on a query's critical path; profile before optimising it.
func RSF[K comparable](rankings ...[]Scored[K]) []Result[K] {
	return RSFWeighted(nil, rankings...)
}

// RSFWeighted is RSF with a per-ranking weight — the score-based analogue of
// RRFWeighted, for tilting the blend toward the dense or the lexical side. weights
// may be nil (all 1) or must have one entry per ranking; a length mismatch panics.
func RSFWeighted[K comparable](weights []float64, rankings ...[]Scored[K]) []Result[K] {
	if weights != nil && len(weights) != len(rankings) {
		panic("fuse: len(weights) must equal number of rankings")
	}

	// See RRFWeighted for why first-appearance order is positional here rather
	// than held in a second map consulted from the sort comparator (A5).
	total := 0
	for _, ranking := range rankings {
		total += len(ranking)
	}
	pos := make(map[K]int, total)
	out := make([]Result[K], 0, total)

	for r, ranking := range rankings {
		if len(ranking) == 0 {
			continue
		}
		w := 1.0
		if weights != nil {
			w = weights[r]
		}
		// lo and hi skip NaN scores: a NaN never compares, so one in ranking[0]
		// would otherwise pin both bounds to NaN for the whole list.
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, s := range ranking {
			if s.Score < lo {
				lo = s.Score
			}
			if s.Score > hi {
				hi = s.Score
			}
		}
		span := hi - lo
		// Finite scores whose spread exceeds MaxFloat64 overflow span to +Inf,
		// and the normalized top item would become Inf/Inf = NaN. Halving both
		// sides keeps the spread finite and leaves the ratio unchanged.
		half := math.IsInf(span, 1) && !math.IsInf(lo, 0) && !math.IsInf(hi, 0)
		if half {
			span = hi/2 - lo/2
		}
		for _, s := range ranking {
			i, ok := pos[s.Key]
			if !ok {
				i = len(out)
				pos[s.Key] = i
				out = append(out, Result[K]{Key: s.Key})
			}
			if s.Score != s.Score {
				continue // a NaN score carries no signal: the item gets 0 from this ranking
			}
			norm := 1.0 // all-equal (or single-item) list: no within-list signal
			switch {
			case half:
				norm = (s.Score/2 - lo/2) / span
			case span > 0:
				norm = (s.Score - lo) / span
			}
			out[i].Score += w * norm
		}
	}

	// Stable, and that is load-bearing: the tie-break now lives in the element
	// positions rather than in a comparator key.
	slices.SortStableFunc(out, func(a, b Result[K]) int {
		switch {
		case a.Score > b.Score:
			return -1
		case a.Score < b.Score:
			return 1
		}
		return 0
	})
	return out
}

// Scores projects a typed result slice to []Scored[K] for RSF — the score-aware
// counterpart of Keys:
//
//	dense := fuse.Scores(annHits, func(h ann.Hit) int { return h.Index },
//	                              func(h ann.Hit) float64 { return h.Score })
func Scores[T any, K comparable](items []T, key func(T) K, score func(T) float64) []Scored[K] {
	out := make([]Scored[K], len(items))
	for i, it := range items {
		out[i] = Scored[K]{Key: key(it), Score: score(it)}
	}
	return out
}
