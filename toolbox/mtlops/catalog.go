//go:build darwin && arm64

package mtlops

import (
	"embed"
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/toolbox/mtlops/mtl"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// The kernels are MSL, in the kernels directory.  Metal compiles them when an
// Accelerator is created, with the compiler that's part of macOS, and caches
// the results.

//go:embed kernels/*.metal
var kernelFS embed.FS

// The kernels' dimensions, which their host code must match.  The kernels see
// them as macros: see kernelDefines.
const (
	// tileSize is the edge length of the tiles of output that a threadgroup
	// computes in the small tiled products, and bigTileSize in the big ones,
	// whose threads each compute a block of bigTileBlock x bigTileBlock.
	tileSize     = 16
	bigTileBlock = 8
	bigTileSize  = 16 * bigTileBlock

	// gemvMaxRows is the most rows of x that the gemv kernels take, and the
	// others how many output features each of their threadgroups computes.
	gemvMaxRows           = 4
	gemvRowsPerGroup      = 8
	gemvQuantRowsPerGroup = 32

	// matmulRowsMax is the most rows of a that the matmul_rows kernels take,
	// which is the size of their threads' accumulator arrays.  On an M5 Pro,
	// 16 made a step of Gemma 4 12B slower, though its global layers have 16
	// rows: the larger arrays cost the other layers, with 2, more than that
	// saved.  The others are how many of y's columns each of their
	// threadgroups computes.
	matmulRowsMax        = 4
	matmulRowsTransBCols = 64
	matmulRowsCols       = 32

	// matmulBlocksMax is the most rows of a that the matmul_blocks kernels
	// take, and matmulBlocksCols how many columns of y each SIMD-group
	// computes.
	matmulBlocksMax  = 16
	matmulBlocksCols = 32

	// deltaRuleColumns is how many value features a threadgroup of the gated
	// delta rule computes, one per thread, and deltaRuleMaxDk the most key
	// features it takes: the size of each thread's column of the state.
	deltaRuleColumns = 64
	deltaRuleMaxDk   = 128

	// elementwiseThreads is the threadgroup size of the elementwise kernels,
	// and elementwiseMaxGroups the most threadgroups they're given; their
	// threads stride over the rest.
	elementwiseThreads   = 256
	elementwiseMaxGroups = 1024

	// rowsMaxGroups is the most threadgroups that the kernels over rows are
	// given; they stride over the rest.
	rowsMaxGroups = 4096
)

// kernelDefines defines the kernels' dimensions.
var kernelDefines = func() string {
	var b strings.Builder
	for _, d := range []struct {
		name string
		v    int
	}{
		{"TILE", tileSize},
		{"BLOCK", bigTileBlock},
		{"BIG_TILE", bigTileSize},
		{"GEMV_MAX_ROWS", gemvMaxRows},
		{"GEMV_ROWS_PER_GROUP", gemvRowsPerGroup},
		{"GEMV_QUANT_ROWS_PER_GROUP", gemvQuantRowsPerGroup},
		{"MATMUL_ROWS_MAX", matmulRowsMax},
		{"MATMUL_ROWS_TRANSB_COLS", matmulRowsTransBCols},
		{"MATMUL_ROWS_COLS", matmulRowsCols},
		{"MATMUL_BLOCKS_COLS", matmulBlocksCols},
		{"DELTA_RULE_COLUMNS", deltaRuleColumns},
		{"DELTA_RULE_MAX_DK", deltaRuleMaxDk},
		{"LSTM_MAX_HIDDEN", tensor.MaxLSTMHidden},
	} {
		fmt.Fprintf(&b, "#define %s %d\n", d.name, d.v)
	}
	return b.String()
}()

// quantDTypes are the block-quantized formats that the kernels read, each of
// which has its own variants of some kernels, labeled with the format's name
// after an underscore, as "dense_Q8_0".
var quantDTypes = []tensor.DType{tensor.Q8_0, tensor.Q4_K, tensor.Q6_K, tensor.F8B128}

// library is a set of kernels compiled together.
type library struct {
	// files are the .metal files, in order, after common.metal.
	files []string
	// defines go before them, after kernelDefines.
	defines string
	// langVersion is the version of MSL they're in; 0 is defaultLangVersion.
	langVersion uint64
	// kernels has, for each kernel, how it uses its buffers, in order: r for
	// those it only reads, and w for those it writes.  Its params follow them.
	kernels map[string]string
	// threads is the kernels' threadgroup size, except for those in
	// threadsOf.
	threads   mtl.Size
	threadsOf map[string]mtl.Size
}

const defaultLangVersion = mtl.LanguageVersion3_2

// source returns the library's MSL.
func (l *library) source() (string, error) {
	src := kernelDefines + l.defines
	for _, f := range append([]string{"common"}, l.files...) {
		b, err := kernelFS.ReadFile("kernels/" + f + ".metal")
		if err != nil {
			return "", err
		}
		// Errors from the compiler name the file and line.
		src += fmt.Sprintf("#line 1 \"%s.metal\"\n%s\n", f, b)
	}
	return src, nil
}

// libraries lists every library but the tensor ops' (see tensorOpLibraries).
func libraries() []library {
	line := func(n int) mtl.Size { return mtl.Size{Width: uint64(n), Height: 1, Depth: 1} }
	ls := []library{
		{
			files:   []string{"activations", "elementwise"},
			threads: line(elementwiseThreads),
			kernels: map[string]string{
				"fill":                "w",
				"copy_words":          "rw",
				"add":                 "rrw",
				"add_into":            "rw",
				"copy":                "rw",
				"relu":                "rw",
				"relu_backprop":       "rrw",
				"add_broadcast":       "rrw",
				"mul":                 "rrw",
				"mul_add_into":        "rrw",
				"activation":          "rw",
				"activation_backprop": "rrw",
				"adam":                "rwww",
				"slice":               "rw",
				"permute":             "rw",
				"rope":                "rrrw",
				"embedding":           "rrw",
				"embedding_f16":       "rrw",
				"embedding_bf16":      "rrw",
				"embedding_f8":        "rrw",
				"embedding_djdw":      "rrw",
				"f32_to_bf16":         "rw",
				"f16_to_bf16":         "rw",
				"to_f32_F8B128":       "rw",
				"f8_to_bf16":          "rw",
				"cross_entropy_grad":  "rrw",
				"col_sum_accumulate":  "rw",
			},
		},
		{
			files:   []string{"rows"},
			threads: line(256),
			kernels: map[string]string{
				"softmax":            "rw",
				"softmax_bf16":       "rw",
				"softmax_backprop":   "rrw",
				"normalize":          "rw",
				"normalize_mul":      "rrw",
				"normalize_backprop": "rrw",
			},
		},
		{
			files:   []string{"products"},
			threads: line(256),
			kernels: map[string]string{
				"dense_big":               "rrrw",
				"dense_big_f16":           "rrrw",
				"dense_big_bf16":          "rrrw",
				"dense_big_f8":            "rrrw",
				"djdw":                    "rrw",
				"djdx":                    "rrw",
				"djdx_f16":                "rrw",
				"djdx_bf16":               "rrw",
				"djdx_f8":                 "rrw",
				"matmul":                  "rrw",
				"matmul_small":            "rrw",
				"matmul_rows":             "rrw",
				"matmul_rows_transb":      "rrw",
				"matmul_blocks":           "rrw",
				"matmul_blocks_transb":    "rrw",
				"conv2d":                  "rrrw",
				"conv2d_djdw":             "rrw",
				"conv2d_djdx":             "rrw",
				"col_sum_partial":         "rw",
				"col_sum_product_partial": "rrw",
			},
			threadsOf: map[string]mtl.Size{"matmul_rows_transb": line(matmulRowsTransBCols)},
		},
		{
			files:   []string{"gemv"},
			threads: line(256),
			kernels: map[string]string{
				"gemv":      "rrrw",
				"gemv_f16":  "rrrw",
				"gemv_bf16": "rrrw",
				"gemv_f8":   "rrrw",
			},
		},
		{
			files:   []string{"activations", "recurrent"},
			threads: line(256),
			kernels: map[string]string{
				"delta_rule":       "rrrrrw",
				"delta_rule_state": "rrrrrww",
				"lstm":             "rrw",
			},
			threadsOf: map[string]mtl.Size{
				"delta_rule":       line(deltaRuleColumns),
				"delta_rule_state": line(deltaRuleColumns),
			},
		},
	}
	elementwise, products, gemv := &ls[0], &ls[2], &ls[3]
	for _, d := range quantDTypes {
		elementwise.kernels["embedding_"+d.String()] = "rrw"
		elementwise.kernels["to_bf16_"+d.String()] = "rw"
		products.kernels["dense_"+d.String()] = "rrrw"
		products.kernels["djdx_"+d.String()] = "rrw"
		gemv.kernels["gemv_"+d.String()] = "rrrw"
	}
	return ls
}
