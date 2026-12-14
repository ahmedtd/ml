package qwen3

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/ahmedtd/ml/models/hfhub"
)

// LoadConfig reads config.json from a model's directory, such as that of
// Qwen/Qwen3-4B, for the whole model, with Head. It rejects the features of
// other Qwen3 models that this package doesn't implement, such as a
// separate output layer.
func LoadConfig(dir string) (Config, error) {
	path := filepath.Join(dir, "config.json")
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, err
	}
	c, err := parseConfig(data)
	if err != nil {
		return Config{}, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

func parseConfig(data []byte) (Config, error) {
	var f struct {
		ModelType         string          `json:"model_type"`
		VocabSize         int             `json:"vocab_size"`
		HiddenSize        int             `json:"hidden_size"`
		IntermediateSize  int             `json:"intermediate_size"`
		NumHiddenLayers   int             `json:"num_hidden_layers"`
		NumAttentionHeads int             `json:"num_attention_heads"`
		NumKeyValueHeads  int             `json:"num_key_value_heads"`
		HeadDim           int             `json:"head_dim"`
		RopeTheta         float64         `json:"rope_theta"`
		RMSNormEps        float32         `json:"rms_norm_eps"`
		HiddenAct         string          `json:"hidden_act"`
		AttentionBias     bool            `json:"attention_bias"`
		RopeScaling       json.RawMessage `json:"rope_scaling"`
		UseSlidingWindow  bool            `json:"use_sliding_window"`
		TieWordEmbeddings bool            `json:"tie_word_embeddings"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return Config{}, err
	}
	switch {
	case f.ModelType != "qwen3":
		return Config{}, fmt.Errorf("model_type %q isn't qwen3", f.ModelType)
	case f.HiddenAct != "silu":
		return Config{}, fmt.Errorf("activation %q isn't supported", f.HiddenAct)
	case f.AttentionBias:
		return Config{}, fmt.Errorf("attention biases aren't supported")
	case len(f.RopeScaling) != 0 && string(f.RopeScaling) != "null":
		return Config{}, fmt.Errorf("RoPE scaling isn't supported")
	case f.UseSlidingWindow:
		return Config{}, fmt.Errorf("sliding window attention isn't supported")
	case !f.TieWordEmbeddings:
		return Config{}, fmt.Errorf("a separate output layer (tie_word_embeddings false) isn't supported")
	case f.NumKeyValueHeads <= 0 || f.NumAttentionHeads%f.NumKeyValueHeads != 0:
		return Config{}, fmt.Errorf("%d query heads don't share %d key heads evenly", f.NumAttentionHeads, f.NumKeyValueHeads)
	case f.RopeTheta <= 0 || f.HeadDim <= 0 || f.HeadDim%2 != 0:
		return Config{}, fmt.Errorf("head size %d, RoPE base %g", f.HeadDim, f.RopeTheta)
	}
	return Config{
		VocabSize: f.VocabSize,
		Width:     f.HiddenSize,
		FF:        f.IntermediateSize,
		Heads:     f.NumAttentionHeads,
		KVHeads:   f.NumKeyValueHeads,
		HeadDim:   f.HeadDim,
		Layers:    f.NumHiddenLayers,
		Theta:     f.RopeTheta,
		Eps:       f.RMSNormEps,
		Head:      true,
	}, nil
}

// DefaultDir returns the directory of Qwen/Qwen3-4B: $ML_QWEN3_DIR if it's
// set, or else the model's snapshot in the Hugging Face cache, as
// "hf download Qwen/Qwen3-4B" leaves it.
func DefaultDir() (string, error) {
	if d := os.Getenv("ML_QWEN3_DIR"); d != "" {
		return d, nil
	}
	return hfhub.Snapshot("Qwen/Qwen3-4B")
}
