package llm

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
)

// LoadSampler returns a model's recommended sampling, from the
// generation_config.json in its directory, as Hugging Face has it. Without
// one, or without do_sample, it's greedy.
func LoadSampler(dir string) (Sampler, error) {
	path := filepath.Join(dir, "generation_config.json")
	data, err := os.ReadFile(path)
	if errors.Is(err, fs.ErrNotExist) {
		return Sampler{}, nil
	}
	if err != nil {
		return Sampler{}, err
	}
	var g struct {
		DoSample    bool     `json:"do_sample"`
		Temperature *float64 `json:"temperature"`
		TopK        *int     `json:"top_k"`
		TopP        *float64 `json:"top_p"`
	}
	if err := json.Unmarshal(data, &g); err != nil {
		return Sampler{}, fmt.Errorf("%s: %w", path, err)
	}
	if !g.DoSample {
		return Sampler{}, nil
	}
	// transformers' defaults.
	s := Sampler{Temperature: 1, TopK: 50, TopP: 1}
	if g.Temperature != nil {
		s.Temperature = *g.Temperature
	}
	if g.TopK != nil {
		s.TopK = *g.TopK
	}
	if g.TopP != nil {
		s.TopP = *g.TopP
	}
	return s, nil
}
