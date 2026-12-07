package autograd

import (
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// countingAcc counts tensor allocations.
type countingAcc struct {
	toolbox.Accelerator
	allocs int
}

func (c *countingAcc) Alloc(shape ...int) (toolbox.Tensor, error) {
	c.allocs++
	return c.Accelerator.Alloc(shape...)
}

func (c *countingAcc) Alloc16(dtype toolbox.DType, shape ...int) (toolbox.Tensor, error) {
	c.allocs++
	return c.Accelerator.Alloc16(dtype, shape...)
}

// attentionBlock builds a small pre-LN transformer block on a Concrete input,
// with frozen weights, and returns its input and output.
func attentionBlock(r *rand.Rand) (x, out *Value) {
	const B, T, D, H = 2, 5, 8, 2
	c := func(shape ...int) *Value { v := randParam(r, shape...); v.Trainable = false; return v }
	x = c(B, T, D)
	h := LayerNorm(x, c(D), c(D), 1e-5)
	attn := Attention(Linear(h, c(D, D), c(D)), Linear(h, c(D, D), c(D)), Linear(h, c(D, D), c(D)), H, 0.5, CausalMask(T))
	x1 := Add(x, Linear(attn, c(D, D), c(D)))
	mlp := Linear(Activate(1, Linear(LayerNorm(x1, c(D), c(D), 1e-5), c(4*D, D), nil)), c(D, 4*D), nil)
	return x, Add(x1, mlp)
}

func TestFrozenGraphHasNoGradients(t *testing.T) {
	_, out := attentionBlock(rand.New(rand.NewSource(1)))
	roots := []*Value{out}
	if err := ForwardEvaluate(simdops.Accelerator{}, roots); err != nil {
		t.Fatal(err)
	}
	for _, v := range TopologicalSort(roots) {
		if v.DJDY != nil {
			t.Fatalf("value %d (op %v) has a gradient after ForwardEvaluate", v.ID, v.Op)
		}
	}

	// Allocate gives the root a gradient (to be filled in by a loss), but
	// nothing else, since nothing is trainable.
	if err := Allocate(simdops.Accelerator{}, roots); err != nil {
		t.Fatal(err)
	}
	for _, v := range TopologicalSort(roots) {
		if (v.DJDY != nil) != (v == out) {
			t.Fatalf("value %d (op %v): has gradient %v, want %v", v.ID, v.Op, v.DJDY != nil, v == out)
		}
	}
}

func TestInferMatchesForwardEvaluate(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			x, out := attentionBlock(rand.New(rand.NewSource(1)))
			roots := []*Value{out}
			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatal(err)
			}
			want := get(t, out).V
			Free(roots)

			counter := &countingAcc{Accelerator: acc}
			if err := Infer(counter, roots); err != nil {
				t.Fatal(err)
			}
			got := get(t, out).V
			for i := range want {
				if got[i] != want[i] {
					t.Fatalf("Infer: out.V[%d] = %v, ForwardEvaluate gave %v", i, got[i], want[i])
				}
			}

			// Only leaves and the root keep values, and recycling must have
			// saved allocations.
			nodes, leaves := 0, 0
			for _, v := range TopologicalSort(roots) {
				nodes++
				if v.Op == OpConcrete {
					leaves++
				}
				if keep := v.Op == OpConcrete || v == out; (v.Y != nil) != keep {
					t.Errorf("value %d (op %v): allocated %v after Infer, want %v", v.ID, v.Op, v.Y != nil, keep)
				}
			}
			t.Logf("%d nodes (%d leaves), %d allocations", nodes, leaves, counter.allocs)
			if counter.allocs >= nodes {
				t.Errorf("Infer made %d allocations for %d nodes; expected recycling", counter.allocs, nodes)
			}

			// Infer again with a new input: the result must follow it.
			xv := get(t, x)
			for i := range xv.V {
				xv.V[i] *= -0.5
			}
			if err := x.Set(counter, xv); err != nil {
				t.Fatal(err)
			}
			if err := Infer(counter, roots); err != nil {
				t.Fatal(err)
			}
			got2 := get(t, out).V
			Free(roots)
			x.Init = xv
			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatal(err)
			}
			for i, w := range get(t, out).V {
				if got2[i] != w {
					t.Fatalf("second Infer: out.V[%d] = %v, ForwardEvaluate gave %v", i, got2[i], w)
				}
			}
			Free(roots)
		})
	}
}

// f16Bits rounds vals to half precision (by truncation, which is fine for
// test data), returning the bits and the exactly widened values.
func f16Bits(vals []float32) ([]uint16, []float32) {
	bits := make([]uint16, len(vals))
	for i, v := range vals {
		f := math.Float32bits(v)
		sign := uint16(f>>16) & 0x8000
		exp := int(f>>23&0xff) - 127 + 15
		if v == 0 || exp <= 0 {
			bits[i] = sign
			continue
		}
		bits[i] = sign | uint16(exp)<<10 | uint16(f>>13&0x3ff)
	}
	wide := make([]float32, len(bits))
	array.F16ToF32(wide, bits)
	return bits, wide
}

// bf16Bits truncates vals to bfloat16, returning the bits and the exactly
// widened values.
func bf16Bits(vals []float32) ([]uint16, []float32) {
	bits := make([]uint16, len(vals))
	for i, v := range vals {
		bits[i] = uint16(math.Float32bits(v) >> 16)
	}
	wide := make([]float32, len(bits))
	array.BF16ToF32(wide, bits)
	return bits, wide
}

func Test16BitWeights(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		for _, format := range []struct {
			dtype tensor.DType
			bits  func([]float32) ([]uint16, []float32)
		}{{tensor.F16, f16Bits}, {tensor.BF16, bf16Bits}} {
			t.Run(name+"/"+format.dtype.String(), func(t *testing.T) {
				r := rand.New(rand.NewSource(2))
				const vocab, in, out = 9, 6, 5
				tableBits, table := format.bits(randParam(r, vocab, in).Init.V)
				wBits, w := format.bits(randParam(r, out, in).Init.V)
				b := randParam(r, out)
				ids := Concrete(&array.AF32{V: []float32{1, 8, 0, 3}, Shape: []int{2, 2}})
				// A trainable scale between the lookup and the F16 linear, so
				// the gradient has to flow back through the F16 weights.
				scale := randParam(r, in)

				build := func(table, w *Value) *Value {
					return Linear(Mul(EmbeddingFrom(ids, table), scale), w, b)
				}
				y16 := build(Concrete16(format.dtype, tableBits, vocab, in), Concrete16(format.dtype, wBits, out, in))
				y32 := build(Concrete(&array.AF32{V: table, Shape: []int{vocab, in}}), Concrete(&array.AF32{V: w, Shape: []int{out, in}}))

				c := make([]float32, 2*2*out)
				for i := range c {
					c[i] = r.Float32()*2 - 1
				}
				run := func(y *Value) (vals, scaleGrad, bGrad []float32) {
					roots := []*Value{y}
					defer Free(roots)
					if err := ForwardEvaluate(acc, roots); err != nil {
						t.Fatal(err)
					}
					setGrad(t, acc, y, c)
					if err := Backpropagate(acc, roots); err != nil {
						t.Fatal(err)
					}
					return get(t, y).V, grad(t, scale).V, grad(t, b).V
				}
				v16, s16, b16 := run(y16)
				v32, s32, b32 := run(y32)
				for _, pair := range []struct {
					name      string
					got, want []float32
				}{{"y", v16, v32}, {"scale gradient", s16, s32}, {"b gradient", b16, b32}} {
					for i := range pair.want {
						if pair.got[i] != pair.want[i] {
							t.Fatalf("%s[%d] = %v with 16-bit weights, %v with F32", pair.name, i, pair.got[i], pair.want[i])
						}
					}
				}
			})
		}
	}
}

func TestF16CantBeTrainable(t *testing.T) {
	w := ConcreteF16(make([]uint16, 6), 2, 3)
	w.Trainable = true
	x := Concrete(array.MakeAF32(1, 3))
	y := Linear(x, w, nil)
	err := Allocate(simdops.Accelerator{}, []*Value{y})
	if err == nil {
		t.Fatal("Allocate succeeded with a trainable F16 value")
	}
	t.Log(err)
}

func TestDropInit(t *testing.T) {
	acc := simdops.Accelerator{}
	w := Concrete(&array.AF32{V: []float32{1, 2, 3}, Shape: []int{3}})
	if err := w.DropInit(); err == nil {
		t.Error("DropInit succeeded on an unallocated value")
	}
	if err := AllocateValues(acc, []*Value{w}); err != nil {
		t.Fatal(err)
	}
	if err := w.DropInit(); err != nil {
		t.Fatal(err)
	}
	if w.Init != nil {
		t.Error("Init still set after DropInit")
	}
	// The uploaded value survives, and is usable.
	y := Add(w, w)
	if err := ForwardEvaluate(acc, []*Value{y}); err != nil {
		t.Fatal(err)
	}
	if got := get(t, y).V; got[2] != 6 {
		t.Errorf("w + w = %v, want [2 4 6]", got)
	}
	// But once freed, it's gone.
	Free([]*Value{y})
	if err := ForwardEvaluate(acc, []*Value{y}); err == nil {
		t.Error("ForwardEvaluate succeeded after Free of a dropped value")
	}
}
