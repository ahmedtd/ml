package gemma4

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// Config is the shape of a Gemma 4 language model, from the text_config of
// its config.json.
type Config struct {
	VocabSize int
	Width     int
	FF        int // hidden size of the gated feed-forward layers
	Heads     int // query heads
	Eps       float32
	// Global[i] says whether layer i attends to the whole context; the
	// others see the last Window tokens.
	Global []bool
	Window int
	// Sliding and Full are the attention of the two kinds of layer.
	Sliding, Full Attention
	// KEqV says that global layers have no value projection: their values
	// are their keys before the key norm and RoPE.
	KEqV bool
	// Softcap bounds the logits to ±Softcap, with Softcap·tanh(x/Softcap).
	Softcap float32
}

// Attention is the shape of one kind of attention layer.
type Attention struct {
	KVHeads int // key and value heads, each shared by Heads/KVHeads query heads
	HeadDim int
	Theta   float64 // RoPE base
	// Rotated is the number of pairs of each head's features that RoPE
	// rotates, the first Rotated of HeadDim/2.  The rest aren't rotated
	// (Gemma 4's "proportional" RoPE), but their frequencies still count
	// in the denominator: pair j turns at Theta^(-2j/HeadDim).
	Rotated int
}

// Layers is the number of layers.
func (c Config) Layers() int { return len(c.Global) }

func (c Config) attention(global bool) Attention {
	if global {
		return c.Full
	}
	return c.Sliding
}

// LoadConfig reads config.json from a model directory, such as that of
// google/gemma-4-12B-it.  It rejects the features of other Gemma 4 models
// that this package doesn't implement: per-layer embeddings, mixture of
// experts, and keys and values shared between layers.
func LoadConfig(dir string) (Config, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Config{}, err
	}
	c, err := parseConfig(data)
	if err != nil {
		return Config{}, fmt.Errorf("%s: %w", filepath.Join(dir, "config.json"), err)
	}
	return c, nil
}

type ropeJSON struct {
	RopeType            string  `json:"rope_type"`
	RopeTheta           float64 `json:"rope_theta"`
	PartialRotaryFactor float64 `json:"partial_rotary_factor"`
	Factor              float64 `json:"factor"`
}

func parseConfig(data []byte) (Config, error) {
	var file struct {
		TextConfig struct {
			VocabSize               int                 `json:"vocab_size"`
			HiddenSize              int                 `json:"hidden_size"`
			IntermediateSize        int                 `json:"intermediate_size"`
			NumHiddenLayers         int                 `json:"num_hidden_layers"`
			NumAttentionHeads       int                 `json:"num_attention_heads"`
			NumKeyValueHeads        int                 `json:"num_key_value_heads"`
			NumGlobalKeyValueHeads  *int                `json:"num_global_key_value_heads"`
			HeadDim                 int                 `json:"head_dim"`
			GlobalHeadDim           int                 `json:"global_head_dim"`
			RMSNormEps              float32             `json:"rms_norm_eps"`
			LayerTypes              []string            `json:"layer_types"`
			SlidingWindow           int                 `json:"sliding_window"`
			RopeParameters          map[string]ropeJSON `json:"rope_parameters"`
			AttentionKEqV           bool                `json:"attention_k_eq_v"`
			FinalLogitSoftcapping   *float32            `json:"final_logit_softcapping"`
			HiddenActivation        string              `json:"hidden_activation"`
			AttentionBias           bool                `json:"attention_bias"`
			HiddenSizePerLayerInput int                 `json:"hidden_size_per_layer_input"`
			EnableMoeBlock          bool                `json:"enable_moe_block"`
			NumKVSharedLayers       int                 `json:"num_kv_shared_layers"`
			UseDoubleWideMLP        bool                `json:"use_double_wide_mlp"`
			TieWordEmbeddings       *bool               `json:"tie_word_embeddings"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &file); err != nil {
		return Config{}, err
	}
	t := file.TextConfig
	switch {
	case t.HiddenSize == 0:
		return Config{}, fmt.Errorf("no text_config")
	case t.HiddenSizePerLayerInput != 0:
		return Config{}, fmt.Errorf("per-layer embeddings (hidden_size_per_layer_input %d) aren't supported", t.HiddenSizePerLayerInput)
	case t.EnableMoeBlock:
		return Config{}, fmt.Errorf("mixture-of-experts layers aren't supported")
	case t.NumKVSharedLayers != 0:
		return Config{}, fmt.Errorf("sharing keys and values between layers isn't supported")
	case t.UseDoubleWideMLP:
		return Config{}, fmt.Errorf("double-wide MLPs aren't supported")
	case t.AttentionBias:
		return Config{}, fmt.Errorf("attention biases aren't supported")
	case t.HiddenActivation != "gelu_pytorch_tanh":
		return Config{}, fmt.Errorf("activation %q isn't supported", t.HiddenActivation)
	case t.TieWordEmbeddings != nil && !*t.TieWordEmbeddings:
		return Config{}, fmt.Errorf("a separate output layer (tie_word_embeddings false) isn't supported")
	case len(t.LayerTypes) != t.NumHiddenLayers:
		return Config{}, fmt.Errorf("%d layer_types for %d layers", len(t.LayerTypes), t.NumHiddenLayers)
	}
	c := Config{
		VocabSize: t.VocabSize,
		Width:     t.HiddenSize,
		FF:        t.IntermediateSize,
		Heads:     t.NumAttentionHeads,
		Eps:       t.RMSNormEps,
		Window:    t.SlidingWindow,
		KEqV:      t.AttentionKEqV,
	}
	if t.FinalLogitSoftcapping != nil {
		c.Softcap = *t.FinalLogitSoftcapping
	}
	for i, lt := range t.LayerTypes {
		switch lt {
		case "sliding_attention":
			c.Global = append(c.Global, false)
		case "full_attention":
			c.Global = append(c.Global, true)
		default:
			return Config{}, fmt.Errorf("layer %d has type %q", i, lt)
		}
	}
	var err error
	if c.Sliding, err = attention(t.RopeParameters["sliding_attention"], t.NumKeyValueHeads, t.HeadDim); err != nil {
		return Config{}, fmt.Errorf("sliding attention: %w", err)
	}
	globalKV := t.NumKeyValueHeads
	if t.NumGlobalKeyValueHeads != nil && t.AttentionKEqV {
		globalKV = *t.NumGlobalKeyValueHeads
	}
	globalDim := t.GlobalHeadDim
	if globalDim == 0 {
		globalDim = 512
	}
	if c.Full, err = attention(t.RopeParameters["full_attention"], globalKV, globalDim); err != nil {
		return Config{}, fmt.Errorf("full attention: %w", err)
	}
	for _, a := range []Attention{c.Sliding, c.Full} {
		if a.KVHeads <= 0 || c.Heads%a.KVHeads != 0 {
			return Config{}, fmt.Errorf("%d query heads don't share %d key heads evenly", c.Heads, a.KVHeads)
		}
	}
	return c, nil
}

func attention(r ropeJSON, kvHeads, headDim int) (Attention, error) {
	if r.Factor != 0 && r.Factor != 1 {
		return Attention{}, fmt.Errorf("RoPE factor %g isn't supported", r.Factor)
	}
	a := Attention{KVHeads: kvHeads, HeadDim: headDim, Theta: r.RopeTheta, Rotated: headDim / 2}
	switch r.RopeType {
	case "default":
	case "proportional":
		p := r.PartialRotaryFactor
		if p == 0 {
			p = 1
		}
		// As transformers' _compute_proportional_rope_parameters.
		a.Rotated = int(p * float64(headDim) / 2)
	default:
		return Attention{}, fmt.Errorf("RoPE type %q isn't supported", r.RopeType)
	}
	if headDim%2 != 0 || a.Theta <= 0 {
		return Attention{}, fmt.Errorf("head size %d, RoPE base %g", headDim, a.Theta)
	}
	return a, nil
}

// DefaultDir returns the directory of google/gemma-4-12B-it: $ML_GEMMA4_DIR
// if it's set, or else the model's snapshot in the Hugging Face cache, as
// "hf download google/gemma-4-12B-it" leaves it.
func DefaultDir() (string, error) {
	if d := os.Getenv("ML_GEMMA4_DIR"); d != "" {
		return d, nil
	}
	hub := os.Getenv("HF_HUB_CACHE")
	if hub == "" {
		home := os.Getenv("HF_HOME")
		if home == "" {
			h, err := os.UserHomeDir()
			if err != nil {
				return "", err
			}
			home = filepath.Join(h, ".cache/huggingface")
		}
		hub = filepath.Join(home, "hub")
	}
	repo := filepath.Join(hub, "models--google--gemma-4-12B-it")
	// refs/main names the snapshot of the main branch.
	ref, err := os.ReadFile(filepath.Join(repo, "refs/main"))
	if err != nil {
		return "", fmt.Errorf("no Gemma 4 model in the Hugging Face cache (set ML_GEMMA4_DIR): %w", err)
	}
	return filepath.Join(repo, "snapshots", strings.TrimSpace(string(ref))), nil
}
