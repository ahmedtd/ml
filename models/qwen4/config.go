package qwen4

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
)

// Config is the shape of a Qwen4 text model.
type Config struct {
	VocabSize int
	Width     int // hidden size of each residual stream
	Eps       float32

	// Full says which layers are (sparse) full attention; the others are
	// Gated DeltaNet linear attention. Its length is the number of layers.
	Full []bool

	// Streams is the number of residual streams of the hyper-connections,
	// and MixRank the rank of the networks that mix them.
	Streams, MixRank int

	// Full attention.
	Heads     int // query heads
	KVHeads   int // key and value heads, each shared by Heads/KVHeads query heads
	HeadDim   int
	RotaryDim int     // features of each head that RoPE rotates, the first ones
	Theta     float64 // RoPE base

	// QSA, the full attention layers' choice of the keys to attend to: each
	// query sees the IndexBudget/IndexBlock blocks of IndexBlock keys whose
	// pooled keys score highest with its IndexHeads index queries, of
	// IndexDim features, and the keys after the last whole block.
	IndexHeads, IndexDim, IndexBudget, IndexBlock int

	// Linear attention.
	LinearKeyHeads   int // each shared by LinearValueHeads/LinearKeyHeads value heads
	LinearValueHeads int
	LinearKeyDim     int
	LinearValueDim   int
	ConvKernel       int  // the causal convolution's width
	SiLUGate         bool // whether the output gate is SiLU rather than sigmoid

	// Mixture of experts: each token goes to ExpertsPerToken of Experts
	// experts, with ExpertFF hidden features, and to a shared expert with
	// SharedFF.
	Experts, ExpertsPerToken, ExpertFF, SharedFF int

	// PLE, the hashed n-gram embeddings added to the residual streams before
	// layer PLELayer (-1 if none): the 2- to NGram-grams of the tokens up to
	// each, hashed by HeadsPerNGram heads each, whose rows of PLEDim/heads
	// features are concatenated, and a causal convolution of PLEKernel taps
	// dilated by NGram. An EOS token resets the n-grams.
	PLELayer      int
	NGram         int
	HeadsPerNGram int
	PLEDim        int
	PLEKernel     int
	EOS           int
}

// Qwen4_35B_A3B is Qwen/Qwen4-35B-A3B's text model.
var Qwen4_35B_A3B = Config{
	VocabSize: 248320,
	Width:     2048,
	Eps:       1e-6,
	Full:      everyFourth(40),
	Streams:   4, MixRank: 256,
	Heads: 16, KVHeads: 2, HeadDim: 256, RotaryDim: 64, Theta: 1e7,
	IndexHeads: 4, IndexDim: 128, IndexBudget: 2048, IndexBlock: 4,
	LinearKeyHeads: 16, LinearValueHeads: 32, LinearKeyDim: 128, LinearValueDim: 128, ConvKernel: 4,
	Experts: 256, ExpertsPerToken: 8, ExpertFF: 512, SharedFF: 512,
	PLELayer: 1, NGram: 3, HeadsPerNGram: 8, PLEDim: 2048, PLEKernel: 4, EOS: 248044,
}

func everyFourth(n int) []bool {
	full := make([]bool, n)
	for i := 3; i < n; i += 4 {
		full[i] = true
	}
	return full
}

// Layers returns the number of layers.
func (c Config) Layers() int { return len(c.Full) }

func (c Config) mixed() int      { return c.Streams * c.Width } // the residual streams' features
func (c Config) keyDim() int     { return c.LinearKeyHeads * c.LinearKeyDim }
func (c Config) valueDim() int   { return c.LinearValueHeads * c.LinearValueDim }
func (c Config) convDim() int    { return 2*c.keyDim() + c.valueDim() }
func (c Config) pleHeads() int   { return (c.NGram - 1) * c.HeadsPerNGram }
func (c Config) pleRow() int     { return c.PLEDim / c.pleHeads() }
func (c Config) pleHistory() int { return (c.PLEKernel - 1) * c.NGram }

// Equal reports whether c and o are the same.
func (c Config) Equal(o Config) bool { return reflect.DeepEqual(c, o) }

// LoadConfig reads the text model's configuration from a directory's
// config.json, as Hugging Face has it: the whole model's, with its
// text_config, or the text model's own.
func LoadConfig(dir string) (Config, error) {
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return Config{}, err
	}
	var f struct {
		TextConfig json.RawMessage `json:"text_config"`
	}
	if err := json.Unmarshal(data, &f); err != nil {
		return Config{}, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	if f.TextConfig != nil {
		data = f.TextConfig
	}
	c, err := parseConfig(data)
	if err != nil {
		return Config{}, fmt.Errorf("%s/config.json: %w", dir, err)
	}
	return c, nil
}

func parseConfig(data []byte) (Config, error) {
	var t struct {
		ModelType        string          `json:"model_type"`
		VocabSize        int             `json:"vocab_size"`
		HiddenSize       int             `json:"hidden_size"`
		Eps              float32         `json:"rms_norm_eps"`
		LayerTypes       []string        `json:"layer_types"`
		Heads            int             `json:"num_attention_heads"`
		KVHeads          int             `json:"num_key_value_heads"`
		HeadDim          int             `json:"head_dim"`
		AttnBias         bool            `json:"attention_bias"`
		HCCount          int             `json:"hc_count"`
		HCLowRank        int             `json:"hc_lowrank"`
		IndexHeads       int             `json:"indexer_n_heads"`
		IndexKVHeads     int             `json:"indexer_kv_heads"`
		IndexDim         int             `json:"indexer_head_dim"`
		IndexBudget      int             `json:"indexer_budget"`
		IndexBlock       int             `json:"indexer_compress_ratio"`
		LinearKeyHeads   int             `json:"linear_num_key_heads"`
		LinearValueHeads int             `json:"linear_num_value_heads"`
		LinearKeyDim     int             `json:"linear_key_head_dim"`
		LinearValueDim   int             `json:"linear_value_head_dim"`
		ConvKernel       int             `json:"linear_conv_kernel_dim"`
		HiddenAct        string          `json:"hidden_act"`
		OutputGate       string          `json:"output_gate_type"`
		Experts          int             `json:"num_experts"`
		ExpertsPerToken  int             `json:"num_experts_per_tok"`
		ExpertFF         int             `json:"moe_intermediate_size"`
		SharedFF         int             `json:"shared_expert_intermediate_size"`
		NormTopK         *bool           `json:"norm_topk_prob"`
		PLELayers        []int           `json:"ple_layer_ids"`
		NGram            int             `json:"ngram_size"`
		HeadsPerNGram    int             `json:"heads_per_ngram"`
		PLEDim           int             `json:"ple_embed_dim"`
		PLEKernel        int             `json:"ple_conv_kernel_size"`
		EOS              json.RawMessage `json:"eos_token_id"`
		Rope             struct {
			Type    string  `json:"rope_type"`
			Theta   float64 `json:"rope_theta"`
			Partial float64 `json:"partial_rotary_factor"`
		} `json:"rope_parameters"`
	}
	if err := json.Unmarshal(data, &t); err != nil {
		return Config{}, err
	}
	switch t.ModelType {
	case "qwen4_moe_text", "qwen4_exp_text":
	default:
		return Config{}, fmt.Errorf("the model is %q, not Qwen4's text model", t.ModelType)
	}
	if t.AttnBias || t.HiddenAct != "silu" || t.Rope.Type != "default" || t.IndexKVHeads != 1 || (t.NormTopK != nil && !*t.NormTopK) {
		return Config{}, fmt.Errorf("unsupported configuration (attention bias %v, activation %q, RoPE %q, %d index key heads, normalized top-k %v)",
			t.AttnBias, t.HiddenAct, t.Rope.Type, t.IndexKVHeads, t.NormTopK)
	}
	gate := t.OutputGate
	if gate == "" {
		gate = t.HiddenAct
	}
	if gate != "sigmoid" && gate != "silu" {
		return Config{}, fmt.Errorf("unsupported output gate %q", gate)
	}
	c := Config{
		VocabSize: t.VocabSize, Width: t.HiddenSize, Eps: t.Eps,
		Streams: t.HCCount, MixRank: t.HCLowRank,
		Heads: t.Heads, KVHeads: t.KVHeads, HeadDim: t.HeadDim,
		RotaryDim: int(float64(t.HeadDim) * t.Rope.Partial), Theta: t.Rope.Theta,
		IndexHeads: t.IndexHeads, IndexDim: t.IndexDim, IndexBudget: t.IndexBudget, IndexBlock: t.IndexBlock,
		LinearKeyHeads: t.LinearKeyHeads, LinearValueHeads: t.LinearValueHeads,
		LinearKeyDim: t.LinearKeyDim, LinearValueDim: t.LinearValueDim, ConvKernel: t.ConvKernel,
		SiLUGate: gate == "silu",
		Experts:  t.Experts, ExpertsPerToken: t.ExpertsPerToken, ExpertFF: t.ExpertFF, SharedFF: t.SharedFF,
		PLELayer: -1, NGram: t.NGram, HeadsPerNGram: t.HeadsPerNGram, PLEDim: t.PLEDim, PLEKernel: t.PLEKernel,
	}
	if c.PLEDim == 0 {
		c.PLEDim = c.Width
	}
	for _, lt := range t.LayerTypes {
		switch lt {
		case "full_attention", "qwen_sparse_attention":
			c.Full = append(c.Full, true)
		case "linear_attention":
			c.Full = append(c.Full, false)
		default:
			return Config{}, fmt.Errorf("unknown layer type %q", lt)
		}
	}
	switch len(t.PLELayers) {
	case 0:
	case 1:
		c.PLELayer = t.PLELayers[0] - 1 // they're numbered from 1
	default:
		return Config{}, fmt.Errorf("PLE on %d layers isn't supported", len(t.PLELayers))
	}
	// The PLE hash resets at the first of the EOS tokens, as transformers'
	// does.
	var eos any
	if err := json.Unmarshal(t.EOS, &eos); err == nil {
		switch e := eos.(type) {
		case float64:
			c.EOS = int(e)
		case []any:
			if len(e) > 0 {
				if f, ok := e[0].(float64); ok {
					c.EOS = int(f)
				}
			}
		}
	}
	return c, c.check()
}

func (c Config) check() error {
	switch {
	case c.Layers() == 0:
		return fmt.Errorf("qwen4: no layers")
	case c.Streams < 2 || c.MixRank < 1:
		return fmt.Errorf("qwen4: %d residual streams mixed at rank %d", c.Streams, c.MixRank)
	case c.KVHeads == 0 || c.Heads%c.KVHeads != 0:
		return fmt.Errorf("qwen4: %d query heads don't share %d key heads evenly", c.Heads, c.KVHeads)
	case c.LinearKeyHeads == 0 || c.LinearValueHeads%c.LinearKeyHeads != 0:
		return fmt.Errorf("qwen4: %d linear value heads don't share %d key heads evenly", c.LinearValueHeads, c.LinearKeyHeads)
	case c.RotaryDim <= 0 || c.RotaryDim%2 != 0 || c.HeadDim%c.RotaryDim != 0 || c.IndexDim%c.RotaryDim != 0:
		return fmt.Errorf("qwen4: RoPE on %d of %d features (and %d index features) isn't supported", c.RotaryDim, c.HeadDim, c.IndexDim)
	case c.IndexHeads < 1 || c.IndexBlock < 1 || c.IndexBudget%c.IndexBlock != 0:
		return fmt.Errorf("qwen4: QSA with %d index heads, a budget of %d and blocks of %d", c.IndexHeads, c.IndexBudget, c.IndexBlock)
	case c.ConvKernel < 1:
		return fmt.Errorf("qwen4: a convolution %d wide", c.ConvKernel)
	case c.Experts < 1 || c.ExpertsPerToken < 1 || c.ExpertsPerToken > c.Experts || c.ExpertFF < 1 || c.SharedFF < 1:
		return fmt.Errorf("qwen4: %d of %d experts with %d features and a shared one with %d", c.ExpertsPerToken, c.Experts, c.ExpertFF, c.SharedFF)
	case c.PLELayer >= c.Layers() || c.PLELayer >= 0 && c.Full[c.PLELayer]:
		return fmt.Errorf("qwen4: PLE before layer %d, which isn't a linear attention layer", c.PLELayer)
	case c.PLELayer >= 0 && (c.NGram < 2 || c.HeadsPerNGram < 1 || c.PLEDim%c.pleHeads() != 0 || c.PLEKernel < 1):
		return fmt.Errorf("qwen4: PLE of %d-grams with %d heads each, %d features and a convolution %d wide", c.NGram, c.HeadsPerNGram, c.PLEDim, c.PLEKernel)
	}
	return nil
}
