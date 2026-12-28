// Package tensor defines the handle type for tensors stored by an
// accelerator (see toolbox.Accelerator), and shape-checking helpers for
// accelerator implementations.
package tensor

import (
	"fmt"
	"slices"
)

// Tensor is a dense tensor stored by an accelerator, for example in GPU
// memory.  Its contents are only reachable through the accelerator that
// allocated it, and it may only be passed to that accelerator.
type Tensor interface {
	// Shape returns the tensor's dimensions.  The caller must not modify
	// the returned slice.
	Shape() []int

	// DType returns how the tensor's elements are stored.
	DType() DType
}

// DType is the storage type of a tensor's elements.
type DType int

const (
	// F32 is IEEE single precision.  All operations accept it.
	F32 DType = iota

	// F16 is IEEE half precision.  It is a storage format for large frozen
	// weights: only the operands documented to accept it do, and the
	// computation is still done in float32.
	F16

	// BF16 is bfloat16: the top 16 bits of a float32.  It is a storage
	// format like F16, with float32's range but less precision.
	BF16

	// F8E4M3 is an 8-bit float with 4 exponent and 3 mantissa bits, the
	// format of "fp8" checkpoints (PyTorch's float8_e4m3fn, safetensors'
	// F8_E4M3): magnitudes up to 448, no infinities, and NaN only as
	// 0x7f and 0xff.  It is a storage format like F16.
	F8E4M3

	// Q8_0, Q4_K and Q6_K are GGML's block-quantized formats, as stored in
	// GGUF files: each block of a row's values (see Block) is stored as
	// small integers and the scales that multiply them, taking 8.5, 4.5 and
	// 6.5625 bits a value.  They're storage formats like F16, for tensors
	// whose last dimension is a whole number of blocks.
	Q8_0
	Q4_K
	Q6_K

	// F8B128 is F8E4M3 values with a scale for each block of 128 of a
	// row's values: a block is the scale (a little-endian float32), then
	// the 128 values, each value being the scale times its F8E4M3.  It holds
	// "fp8" checkpoints with block scales (weight_scale_inv) exactly, a 2-D
	// block's scale repeated in each of its rows; 8.25 bits a value.  It's a
	// block-quantized format like Q8_0.
	F8B128
)

// Is16 reports whether d is one of the 16-bit storage formats, F16 and BF16.
func (d DType) Is16() bool { return d == F16 || d == BF16 }

// IsQuant reports whether d is one of the block-quantized formats.
func (d DType) IsQuant() bool { return d == Q8_0 || d == Q4_K || d == Q6_K || d == F8B128 }

// Block returns the number of values in a block of a block-quantized
// format, and the block's size in bytes.  It returns zeros for other
// formats.
func (d DType) Block() (values, bytes int) {
	switch d {
	case Q8_0:
		return 32, 34
	case Q4_K:
		return 256, 144
	case Q6_K:
		return 256, 210
	case F8B128:
		return 128, 132
	}
	return 0, 0
}

// QuantBytes checks that shape can be stored in the block-quantized format
// d, and returns the number of bytes it takes.
func (d DType) QuantBytes(shape []int) (int, error) {
	values, bytes := d.Block()
	if values == 0 {
		return 0, fmt.Errorf("%v isn't a block-quantized format", d)
	}
	if err := CheckValidShape(shape); err != nil {
		return 0, err
	}
	if len(shape) == 0 || shape[len(shape)-1]%values != 0 {
		return 0, fmt.Errorf("shape %v can't be stored in %v, whose blocks are %d values of the last dimension", shape, d, values)
	}
	return Size(shape) / values * bytes, nil
}

func (d DType) String() string {
	switch d {
	case F32:
		return "F32"
	case F16:
		return "F16"
	case BF16:
		return "BF16"
	case F8E4M3:
		return "F8_E4M3"
	case Q8_0:
		return "Q8_0"
	case Q4_K:
		return "Q4_K"
	case Q6_K:
		return "Q6_K"
	case F8B128:
		return "F8B128"
	}
	return fmt.Sprintf("DType(%d)", int(d))
}

// Size returns the number of elements in a tensor of the given shape.
func Size(shape []int) int {
	n := 1
	for _, s := range shape {
		n *= s
	}
	return n
}

// CheckShape verifies that t has exactly the given shape.  name is used in
// the error message.
func CheckShape(name string, t Tensor, shape ...int) error {
	if !slices.Equal(t.Shape(), shape) {
		return fmt.Errorf("%s has shape %v, want %v", name, t.Shape(), shape)
	}
	return nil
}

// CheckRank verifies that t has the given rank.  name is used in the error
// message.
func CheckRank(name string, t Tensor, rank int) error {
	if len(t.Shape()) != rank {
		return fmt.Errorf("%s must be rank %d, got shape %v", name, rank, t.Shape())
	}
	return nil
}

// CheckSameSize verifies that a and b have the same number of elements.
func CheckSameSize(aName string, a Tensor, bName string, b Tensor) error {
	if Size(a.Shape()) != Size(b.Shape()) {
		return fmt.Errorf("%s has shape %v but %s has shape %v; want the same number of elements", aName, a.Shape(), bName, b.Shape())
	}
	return nil
}

// CheckValidShape verifies that shape has no negative dimensions.
func CheckValidShape(shape []int) error {
	for _, s := range shape {
		if s < 0 {
			return fmt.Errorf("invalid shape %v", shape)
		}
	}
	return nil
}

// EmbeddingShapes validates the shapes for an embedding lookup: a table w
// (vocabSize, dim), token IDs ids of any shape with n elements, and an output
// or output gradient y of shape ids.Shape ++ [dim].  yName is used in the
// error message, as is wName for w.
func EmbeddingShapes(wName string, w, ids Tensor, yName string, y Tensor) (vocabSize, dim, n int, err error) {
	if err := CheckRank(wName, w, 2); err != nil {
		return 0, 0, 0, err
	}
	vocabSize, dim = w.Shape()[0], w.Shape()[1]
	if err := CheckShape(yName, y, append(slices.Clone(ids.Shape()), dim)...); err != nil {
		return 0, 0, 0, err
	}
	return vocabSize, dim, Size(ids.Shape()), nil
}

// CheckSuffix verifies that t's shape equals the trailing dimensions of
// shape, so that t can be broadcast over a tensor of that shape by repeating
// it along the leading dimensions.  For example, (3, 4) and (4) are suffixes
// of (2, 3, 4).  name and ofName are used in the error message.
func CheckSuffix(name string, t Tensor, ofName string, shape []int) error {
	ts := t.Shape()
	if len(ts) > len(shape) || !slices.Equal(ts, shape[len(shape)-len(ts):]) {
		return fmt.Errorf("%s has shape %v, which isn't a suffix of %s's shape %v", name, ts, ofName, shape)
	}
	return nil
}

// MaxPermuteRank is the highest rank Permute supports.
const MaxPermuteRank = 8

// PermuteShape validates perm as a permutation of the axes of a tensor of the
// given shape, and returns the permuted shape: out[i] = shape[perm[i]].
func PermuteShape(shape, perm []int) ([]int, error) {
	if len(perm) != len(shape) {
		return nil, fmt.Errorf("permutation %v has length %d, want the rank of %v", perm, len(perm), shape)
	}
	if len(shape) > MaxPermuteRank {
		return nil, fmt.Errorf("permute of rank %d exceeds maximum %d", len(shape), MaxPermuteRank)
	}
	seen := make([]bool, len(perm))
	out := make([]int, len(perm))
	for i, p := range perm {
		if p < 0 || p >= len(perm) || seen[p] {
			return nil, fmt.Errorf("%v is not a permutation of 0..%d", perm, len(perm)-1)
		}
		seen[p] = true
		out[i] = shape[p]
	}
	return out, nil
}

// InversePermutation returns the permutation that undoes perm.
func InversePermutation(perm []int) []int {
	inv := make([]int, len(perm))
	for i, p := range perm {
		inv[p] = i
	}
	return inv
}

// Strides returns the row-major strides of a tensor of the given shape.
func Strides(shape []int) []int {
	s := make([]int, len(shape))
	n := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = n
		n *= shape[i]
	}
	return s
}

// DenseShapes validates the shapes of a dense layer's weights w (outputSize,
// inputSize) and a batch-major tensor bx (batch..., inputSize), with at least
// one leading batch dimension.  batchSize is the product of bx's leading
// dimensions.
func DenseShapes(w, bx Tensor, bxName string) (batchSize, inputSize, outputSize int, err error) {
	if err := CheckRank("w", w, 2); err != nil {
		return 0, 0, 0, err
	}
	outputSize, inputSize = w.Shape()[0], w.Shape()[1]
	s := bx.Shape()
	if len(s) < 2 || s[len(s)-1] != inputSize {
		return 0, 0, 0, fmt.Errorf("%s has shape %v, want (batch..., %d)", bxName, s, inputSize)
	}
	return Size(s[:len(s)-1]), inputSize, outputSize, nil
}

// CheckBatchShape verifies that t has the shape of bx with its last
// dimension replaced by n: the shape of a dense layer's output (or output
// gradient) given its input bx, or vice versa.
func CheckBatchShape(name string, t, bx Tensor, n int) error {
	s := bx.Shape()
	return CheckShape(name, t, append(slices.Clone(s[:len(s)-1]), n)...)
}

// SliceShapes validates the shapes of a slice along an axis: small must have
// big's shape, except along axis, where it may be shorter, and the block it
// corresponds to, starting at start, must fit in big.  It returns the sizes
// that index the block, viewing big as (outer, bigLen, inner) and small as
// (outer, smallLen, inner).
func SliceShapes(bigName string, big Tensor, smallName string, small Tensor, axis, start int) (outer, bigLen, smallLen, inner int, err error) {
	bs, ss := big.Shape(), small.Shape()
	if axis < 0 || axis >= len(bs) {
		return 0, 0, 0, 0, fmt.Errorf("axis %d is out of range for %s's shape %v", axis, bigName, bs)
	}
	want := slices.Clone(bs)
	want[axis] = 0
	if len(ss) == len(bs) {
		want[axis] = ss[axis]
	}
	if !slices.Equal(ss, want) {
		return 0, 0, 0, 0, fmt.Errorf("%s has shape %v, want %s's shape %v with a different length along axis %d", smallName, ss, bigName, bs, axis)
	}
	if start < 0 || start+ss[axis] > bs[axis] {
		return 0, 0, 0, 0, fmt.Errorf("block [%d, %d) along axis %d is out of range for %s's shape %v", start, start+ss[axis], axis, bigName, bs)
	}
	return Size(bs[:axis]), bs[axis], ss[axis], Size(bs[axis+1:]), nil
}

// DeltaRuleShapes validates the shapes of a gated delta rule (see
// toolbox.Accelerator.GatedDeltaRule): q and k (T, Hk, Dk), v and y (T, Hv,
// Dv), g and beta (T, Hv), with Hv a multiple of Hk, and the states s (Hv,
// Dk, Dv) unless s is nil.  It returns T, Hk, Hv, Dk and Dv.
func DeltaRuleShapes(q, k, v, g, beta, s, y Tensor) (t, hk, hv, dk, dv int, err error) {
	var ss []int
	if s != nil {
		ss = s.Shape()
	}
	return CheckDeltaRule(q.Shape(), k.Shape(), v.Shape(), g.Shape(), beta.Shape(), ss, y.Shape())
}

// CheckDeltaRule is DeltaRuleShapes, given the shapes; s is nil if there are
// no states.
func CheckDeltaRule(q, k, v, g, beta, s, y []int) (t, hk, hv, dk, dv int, err error) {
	if len(q) != 3 || len(v) != 3 || q[0] != v[0] || q[1] == 0 || v[1]%q[1] != 0 {
		return 0, 0, 0, 0, 0, fmt.Errorf("q has shape %v and v %v, want (T, Hk, Dk) and (T, Hv, Dv) with Hv a multiple of Hk", q, v)
	}
	t, hk, dk, hv, dv = q[0], q[1], q[2], v[1], v[2]
	for _, c := range []struct {
		name       string
		got, shape []int
	}{{"k", k, q}, {"y", y, v}, {"g", g, []int{t, hv}}, {"beta", beta, []int{t, hv}}} {
		if !slices.Equal(c.got, c.shape) {
			return 0, 0, 0, 0, 0, fmt.Errorf("%s has shape %v, want %v", c.name, c.got, c.shape)
		}
	}
	if s != nil && !slices.Equal(s, []int{hv, dk, dv}) {
		return 0, 0, 0, 0, 0, fmt.Errorf("s has shape %v, want %v", s, []int{hv, dk, dv})
	}
	return t, hk, hv, dk, dv, nil
}

// MaxLSTMHidden is the largest hidden size that Accelerator.LSTM supports.
const MaxLSTMHidden = 1024

// CheckLSTM validates the shapes of an LSTM's recurrence (see
// toolbox.Accelerator.LSTM): z (Batch..., T, 4H), w (4H, H) and y (Batch...,
// T, H).  It returns the number of sequences, T and H.
func CheckLSTM(z, w, y []int) (n, t, h int, err error) {
	if len(w) != 2 || w[0] != 4*w[1] {
		return 0, 0, 0, fmt.Errorf("w has shape %v, want (4H, H)", w)
	}
	h = w[1]
	if h > MaxLSTMHidden {
		return 0, 0, 0, fmt.Errorf("the hidden size is %d, more than %d", h, MaxLSTMHidden)
	}
	r := len(z)
	if r < 2 || z[r-1] != 4*h {
		return 0, 0, 0, fmt.Errorf("z has shape %v, want (batch..., T, %d)", z, 4*h)
	}
	if want := append(slices.Clone(z[:r-1]), h); !slices.Equal(y, want) {
		return 0, 0, 0, fmt.Errorf("y has shape %v, want %v", y, want)
	}
	return Size(z[:r-2]), z[r-2], h, nil
}

// RopeShapes validates the shapes of a rotary embedding: x (Batch..., T, H,
// D) with D even, an output y of the same shape, and cos and sin tables
// (T, D/2).  It returns T, H, and D/2.
func RopeShapes(x, cos, sin, y Tensor) (t, h, half int, err error) {
	s := x.Shape()
	if len(s) < 3 || s[len(s)-1]%2 != 0 {
		return 0, 0, 0, fmt.Errorf("x has shape %v, want (batch..., T, H, D) with D even", s)
	}
	t, h, half = s[len(s)-3], s[len(s)-2], s[len(s)-1]/2
	if err := CheckShape("y", y, s...); err != nil {
		return 0, 0, 0, err
	}
	if err := CheckShape("cos", cos, t, half); err != nil {
		return 0, 0, 0, err
	}
	if err := CheckShape("sin", sin, t, half); err != nil {
		return 0, 0, 0, err
	}
	return t, h, half, nil
}
