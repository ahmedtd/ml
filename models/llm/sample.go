// Package llm has what language models share: choosing the next token from
// a model's scores.
package llm

import (
	"math"
	"math/rand/v2"
	"slices"
)

// Sampler chooses the next token from a model's logits, the unnormalized log
// probabilities of each token. The zero Sampler is greedy.
type Sampler struct {
	// Temperature divides the logits: below 1 makes likely tokens more so.
	// At 0 or below, the most likely token is always chosen.
	Temperature float64
	// TopK keeps only the K most likely tokens, if above 0.
	TopK int
	// TopP keeps only the most likely tokens whose probabilities, after
	// TopK, add up to at least TopP, if it's in (0, 1).
	TopP float64
	// RepeatPenalty, if above 1, makes the tokens among the last
	// RepeatLastN of the context less likely, as llama.cpp's repeat
	// penalty does: their positive logits are divided by it and their
	// negative ones multiplied.  It's applied by SampleAfter, not Sample.
	RepeatPenalty float64
	// RepeatLastN is the number of tokens RepeatPenalty looks back over: 64
	// if 0, as Ollama's default, and the whole context if negative.
	RepeatLastN int
	// Rand is the source of randomness; nil means the global one.
	Rand *rand.Rand
}

// SampleAfter chooses a token to follow context, applying RepeatPenalty.
// It doesn't change logits.
func (s *Sampler) SampleAfter(logits []float32, context []int) int {
	if s.RepeatPenalty <= 1 {
		return s.Sample(logits)
	}
	n := s.RepeatLastN
	if n == 0 {
		n = 64
	}
	if n > 0 && n < len(context) {
		context = context[len(context)-n:]
	}
	saved := map[int]float32{}
	for _, id := range context {
		if _, done := saved[id]; done || id < 0 || id >= len(logits) {
			continue
		}
		saved[id] = logits[id]
		if logits[id] > 0 {
			logits[id] /= float32(s.RepeatPenalty)
		} else {
			logits[id] *= float32(s.RepeatPenalty)
		}
	}
	defer func() {
		for id, x := range saved {
			logits[id] = x
		}
	}()
	return s.Sample(logits)
}

// Sample chooses a token: an index into logits.
func (s *Sampler) Sample(logits []float32) int {
	if s.Temperature <= 0 || s.TopK == 1 {
		return argmax(logits)
	}
	ids := top(logits, s.TopK)
	// Probabilities, in decreasing order, relative to the first.
	p := make([]float64, len(ids))
	sum := 0.0
	for i, id := range ids {
		p[i] = math.Exp(float64(logits[id]-logits[ids[0]]) / s.Temperature)
		sum += p[i]
	}
	if s.TopP > 0 && s.TopP < 1 {
		kept := 0.0
		for i := range p {
			kept += p[i]
			if kept >= s.TopP*sum {
				p, sum = p[:i+1], kept
				break
			}
		}
	}
	r := rand.Float64
	if s.Rand != nil {
		r = s.Rand.Float64
	}
	x := r() * sum
	for i := range p {
		if x -= p[i]; x < 0 {
			return ids[i]
		}
	}
	return ids[len(p)-1] // rounding
}

func argmax(xs []float32) int {
	best := 0
	for i, x := range xs {
		if x > xs[best] {
			best = i
		}
	}
	return best
}

// top returns the indices of the k largest logits (all of them if k <= 0),
// largest first. NaNs are never chosen.
func top(logits []float32, k int) []int {
	if k <= 0 || k > len(logits) {
		k = len(logits)
	}
	less := func(a, b int) bool { return logits[a] < logits[b] || logits[a] == logits[b] && a > b }
	if k == len(logits) {
		ids := make([]int, 0, len(logits))
		for i, x := range logits {
			if !math.IsNaN(float64(x)) {
				ids = append(ids, i)
			}
		}
		slices.SortFunc(ids, func(a, b int) int {
			if less(b, a) {
				return -1
			}
			return 1
		})
		return ids
	}
	// ids is sorted, largest first. Most logits are below its last, so
	// inserting is rare.
	ids := make([]int, 0, k+1)
	for i, x := range logits {
		if math.IsNaN(float64(x)) || len(ids) == k && !less(ids[k-1], i) {
			continue
		}
		j, _ := slices.BinarySearchFunc(ids, i, func(a, b int) int {
			if less(b, a) {
				return -1
			}
			return 1
		})
		ids = slices.Insert(ids, j, i)
		if len(ids) > k {
			ids = ids[:k]
		}
	}
	return ids
}
