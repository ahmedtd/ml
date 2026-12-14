package gemma4

import (
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/gguf"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// weights are a checkpoint's tensors, by their names in HF's checkpoints.
type weights interface {
	// shape returns a tensor's shape, outermost first, or an error if
	// there's no such tensor or it's stored in a way that can't be read.
	shape(name string) ([]int, error)
	// vector reads a tensor as float32.
	vector(name string) ([]float32, error)
	// rows returns rows [i, i+n) of a matrix as BF16 bits.  The result may
	// be the checkpoint's memory, which mustn't be changed.
	rows(name string, i, n int) ([]uint16, error)
	// row reads row i of a matrix into dst.
	row(name string, i int, dst []float32) error
	// quantized returns a matrix's blocks, if it's stored in a
	// block-quantized format that accelerators accept (see
	// tensor.DType.IsQuant).  The result is the checkpoint's memory, which
	// mustn't be changed.
	quantized(name string) (tensor.DType, []byte, bool)
	close() error
}

// safetensors are weights from HF's safetensors files, which must be BF16.
type safetensors struct{ c *array.MappedCheckpoint }

func (s safetensors) shape(name string) ([]int, error) {
	info, ok := s.c.Tensors[name]
	switch {
	case !ok:
		return nil, fmt.Errorf("no tensor named %q", name)
	case info.DType != "BF16":
		return nil, fmt.Errorf("tensor %q is %s; only BF16 is supported", name, info.DType)
	}
	return info.Shape, nil
}

func (s safetensors) vector(name string) ([]float32, error) {
	a, err := s.c.ReadAF32(name)
	if err != nil {
		return nil, err
	}
	return a.V, nil
}

func (s safetensors) rows(name string, i, n int) ([]uint16, error) {
	bits, _, err := s.c.View16(name)
	if err != nil {
		return nil, err
	}
	cols := s.c.Tensors[name].Shape[1]
	return bits[i*cols : (i+n)*cols], nil
}

func (s safetensors) row(name string, i int, dst []float32) error {
	bits, err := s.rows(name, i, 1)
	if err != nil {
		return err
	}
	array.BF16ToF32(dst, bits)
	return nil
}

func (s safetensors) quantized(string) (tensor.DType, []byte, bool) { return 0, nil, false }

func (s safetensors) close() error { return s.c.Close() }

// ggufWeights are weights from a GGUF file, as llama.cpp converts Gemma 4,
// which are dequantized as they're read, but for the matrices that can stay
// quantized (see quantized).  The tensors are the same as HF's,
// renamed: there's no offset in the norms, or reordering of rows.
type ggufWeights struct{ f *gguf.File }

// ggufNames maps the names of a layer's tensors in HF's checkpoints, after
// "layers.N.", to those in GGUF files, after "blk.N.".
var ggufNames = map[string]string{
	"input_layernorm.weight":            "attn_norm.weight",
	"post_attention_layernorm.weight":   "post_attention_norm.weight",
	"pre_feedforward_layernorm.weight":  "ffn_norm.weight",
	"post_feedforward_layernorm.weight": "post_ffw_norm.weight",
	"self_attn.q_proj.weight":           "attn_q.weight",
	"self_attn.k_proj.weight":           "attn_k.weight",
	"self_attn.v_proj.weight":           "attn_v.weight",
	"self_attn.o_proj.weight":           "attn_output.weight",
	"self_attn.q_norm.weight":           "attn_q_norm.weight",
	"self_attn.k_norm.weight":           "attn_k_norm.weight",
	"mlp.gate_proj.weight":              "ffn_gate.weight",
	"mlp.up_proj.weight":                "ffn_up.weight",
	"mlp.down_proj.weight":              "ffn_down.weight",
	"layer_scalar":                      "layer_output_scale.weight",
}

// ggufName returns the GGUF name of a tensor named as in HF's checkpoints.
func ggufName(name string) string {
	rest, ok := strings.CutPrefix(name, prefix)
	if !ok {
		return name // lm_head.weight, which GGUF calls output.weight
	}
	switch rest {
	case "embed_tokens.weight":
		return "token_embd.weight"
	case "norm.weight":
		return "output_norm.weight"
	}
	var layer int
	var tail string
	if _, err := fmt.Sscanf(rest, "layers.%d.%s", &layer, &tail); err == nil {
		if g, ok := ggufNames[tail]; ok {
			return fmt.Sprintf("blk.%d.%s", layer, g)
		}
	}
	return name
}

func (g ggufWeights) shape(name string) ([]int, error) {
	if name == "lm_head.weight" {
		name = "output.weight"
	} else {
		name = ggufName(name)
	}
	info, ok := g.f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("no tensor named %q", name)
	}
	if _, _, err := g.f.Raw(name); err != nil {
		return nil, err
	}
	return info.Shape(), nil
}

func (g ggufWeights) vector(name string) ([]float32, error) {
	v, _, err := g.f.ReadF32(ggufName(name))
	return v, err
}

func (g ggufWeights) rows(name string, i, n int) ([]uint16, error) {
	name = ggufName(name)
	bits := make([]uint16, n*g.f.Tensors[name].Dims[0])
	if err := g.f.RowsBF16(name, i, n, bits); err != nil {
		return nil, err
	}
	return bits, nil
}

func (g ggufWeights) row(name string, i int, dst []float32) error {
	return g.f.Rows(ggufName(name), i, 1, dst)
}

// ggufTypes are the GGUF types that accelerators accept, as their dtypes.
var ggufTypes = map[gguf.Type]tensor.DType{gguf.Q8_0: tensor.Q8_0, gguf.Q4_K: tensor.Q4_K, gguf.Q6_K: tensor.Q6_K}

func (g ggufWeights) quantized(name string) (tensor.DType, []byte, bool) {
	b, info, err := g.f.Raw(ggufName(name))
	dtype, ok := ggufTypes[info.Type]
	if err != nil || !ok {
		return 0, nil, false
	}
	return dtype, b, true
}

func (g ggufWeights) close() error { return g.f.Close() }
