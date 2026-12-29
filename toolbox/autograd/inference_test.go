package autograd

import (
	"math"
	"math/rand"
	"slices"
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

// TestInferrerReusesTensors checks that an Inferrer allocates nothing when
// it evaluates a graph again, and that Set16 swaps 16-bit weights between
// evaluations, as streaming a large model's blocks does.
func TestInferrerReusesTensors(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(3))
			const in, out = 6, 5
			wA, wideA := bf16Bits(randParam(r, out, in).Init.V)
			wB, wideB := bf16Bits(randParam(r, out, in).Init.V)
			x := randParam(r, 2, in)
			x.Trainable = false
			b := randParam(r, out)
			b.Trainable = false
			w1 := randParam(r, in, in)
			w1.Trainable = false
			w := Concrete16(tensor.BF16, wA, out, in)
			y := Linear(Activate(1, Linear(x, w1, nil)), w, b)
			roots := []*Value{y}
			defer Free(roots)

			// The expected results, with F32 weights.
			want := func(wide []float32) []float32 {
				y32 := Linear(Activate(1, Linear(x, w1, nil)), Concrete(&array.AF32{V: wide, Shape: []int{out, in}}), b)
				r := []*Value{y32}
				defer Free(r)
				if err := Infer(acc, r); err != nil {
					t.Fatal(err)
				}
				return get(t, y32).V
			}
			wantA, wantB := want(wideA), want(wideB)
			if wantA[0] == wantB[0] {
				t.Fatal("the test weights don't affect y")
			}

			counter := &countingAcc{Accelerator: acc}
			inf := NewInferrer(counter)
			defer inf.Close()
			check := func(label string, want []float32) {
				t.Helper()
				if err := inf.Infer(roots); err != nil {
					t.Fatal(err)
				}
				got := get(t, y).V
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("%s: y[%d] = %v, want %v", label, i, got[i], want[i])
					}
				}
			}
			check("first", wantA)
			first := counter.allocs
			if err := w.Set16(counter, wB); err != nil {
				t.Fatal(err)
			}
			check("after Set16", wantB)
			if counter.allocs != first {
				t.Errorf("second Infer made %d allocations, want 0", counter.allocs-first)
			}
			if err := y.Set16(counter, wB); err == nil {
				t.Error("Set16 on an F32 value succeeded")
			}
		})
	}
}

// TestHeadAttentionMatchesAttention checks HeadAttention, chunked or not,
// against Attention without a mask.
func TestHeadAttentionMatchesAttention(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(4))
			const B, H, Tq, Tk, Dh = 2, 3, 7, 5, 4
			q, k, v := randParam(r, B, Tq, H*Dh), randParam(r, B, Tk, H*Dh), randParam(r, B, Tk, H*Dh)
			want := Attention(q, k, v, H, 0.3, nil)
			heads := func(x *Value, t int) *Value { return Permute(Reshape(x, B, t, H, Dh), 0, 2, 1, 3) }
			for _, chunk := range []int{0, 1, 3, 7, 100} {
				got := Reshape(Permute(HeadAttention(heads(q, Tq), heads(k, Tk), heads(v, Tk), 0.3, chunk), 0, 2, 1, 3), B, Tq, H*Dh)
				roots := []*Value{want, got}
				if err := Infer(acc, roots); err != nil {
					t.Fatal(err)
				}
				w, g := get(t, want).V, get(t, got).V
				for i := range w {
					if math.Abs(float64(g[i]-w[i])) > 1e-6 {
						t.Fatalf("chunk %d: out[%d] = %v, Attention gives %v", chunk, i, g[i], w[i])
					}
				}
				Free(roots)
			}
		})
	}
}

// TestFusedAttention checks FusedAttention against HeadAttention.
func TestFusedAttention(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(5))
			q, k, v := randParam(r, 2, 3, 7, 4), randParam(r, 2, 3, 5, 4), randParam(r, 2, 3, 5, 4)
			want, got := HeadAttention(q, k, v, 0.3, 0), FusedAttention(q, k, v, 0.3)
			roots := []*Value{want, got}
			defer Free(roots)
			if err := Infer(acc, roots); err != nil {
				t.Fatal(err)
			}
			w, g := get(t, want).V, get(t, got).V
			for i := range w {
				if math.Abs(float64(g[i]-w[i])) > 1e-6 {
					t.Fatalf("out[%d] = %v, HeadAttention gives %v", i, g[i], w[i])
				}
			}
		})
	}
}

// TestFusedAttentionGradient checks FusedAttention's gradients against
// HeadAttention's, with the queries in one chunk and in several, the last of
// them smaller, and with gradients needed for only some of the inputs.
func TestFusedAttentionGradient(t *testing.T) {
	defer func(n int) { attentionGradScores = n }(attentionGradScores)
	const B, H, Tq, Tk, Dh = 1, 2, 300, 140, 16
	for name, acc := range testAccelerators(t) {
		for _, c := range []struct {
			name    string
			scores  int
			q, k, v bool
		}{
			{"one chunk", 1 << 25, true, true, true},
			{"chunks", 1, true, true, true},
			{"chunks, q", 1, true, false, false},
			{"chunks, k", 1, false, true, false},
			{"chunks, v", 1, false, false, true},
		} {
			t.Run(name+"/"+c.name, func(t *testing.T) {
				attentionGradScores = c.scores
				grads := func(build func(q, k, v *Value) *Value) [][]float32 {
					r := rand.New(rand.NewSource(6))
					q, k, v := randParam(r, B, H, Tq, Dh), randParam(r, B, H, Tk, Dh), randParam(r, B, H, Tk, Dh)
					q.Trainable, k.Trainable, v.Trainable = c.q, c.k, c.v
					out := build(q, k, v)
					roots := []*Value{out}
					defer Free(roots)
					if err := ForwardEvaluate(acc, roots); err != nil {
						t.Fatal(err)
					}
					setGrad(t, acc, out, randParam(r, out.Shape...).Init.V)
					// Twice, to check that gradients are cleared in between.
					for range 2 {
						if err := Backpropagate(acc, roots); err != nil {
							t.Fatal(err)
						}
					}
					var gs [][]float32
					for _, p := range []*Value{q, k, v} {
						if p.Trainable {
							gs = append(gs, grad(t, p).V)
						}
					}
					return gs
				}
				want := grads(func(q, k, v *Value) *Value { return HeadAttention(q, k, v, 0.3, 0) })
				got := grads(func(q, k, v *Value) *Value { return FusedAttention(q, k, v, 0.3) })
				for i := range want {
					var maxErr, maxAbs float64
					for j, w := range want[i] {
						maxErr = max(maxErr, math.Abs(float64(got[i][j]-w)))
						maxAbs = max(maxAbs, math.Abs(float64(w)))
					}
					if !(maxErr <= 1e-5*maxAbs) || maxAbs == 0 {
						t.Errorf("gradient %d: max |err| %g, of max |value| %g", i, maxErr, maxAbs)
					}
				}
			})
		}
	}
}

// sizeAcc totals the elements of the tensors allocated on it.
type sizeAcc struct {
	toolbox.Accelerator
	elements int
}

func (c *sizeAcc) Alloc(shape ...int) (toolbox.Tensor, error) {
	c.elements += tensor.Size(shape)
	return c.Accelerator.Alloc(shape...)
}

// TestHeadAttentionChunksSaveMemory checks that Infer runs a chunked
// HeadAttention one chunk at a time, so that only one chunk's scores are
// allocated.
func TestHeadAttentionChunksSaveMemory(t *testing.T) {
	const B, H, T, Dh = 1, 2, 64, 4
	allocated := func(chunk int) int {
		r := rand.New(rand.NewSource(5))
		q, k, v := randParam(r, B, H, T, Dh), randParam(r, B, H, T, Dh), randParam(r, B, H, T, Dh)
		out := HeadAttention(q, k, v, 0.5, chunk)
		roots := []*Value{out}
		defer Free(roots)
		acc := &sizeAcc{Accelerator: simdops.Accelerator{}}
		if err := Infer(acc, roots); err != nil {
			t.Fatal(err)
		}
		return acc.elements
	}
	whole, chunked := allocated(0), allocated(8)
	t.Logf("allocated %d elements unchunked, %d in chunks of 8", whole, chunked)
	// Unchunked, the scores and their softmax are 2 * B*H*T*T elements; in
	// chunks, an eighth of that, plus the slices and concatenated output.
	if scores := 2 * B * H * T * T; chunked > whole-scores*3/4 {
		t.Errorf("chunked attention allocated %d elements, unchunked %d: chunks don't seem to be recycled", chunked, whole)
	}
}

// liveAcc tracks the elements allocated and not yet freed, and their peak.
type liveAcc struct {
	toolbox.Accelerator
	live, peak int
}

func (c *liveAcc) Alloc(shape ...int) (toolbox.Tensor, error) {
	c.live += tensor.Size(shape)
	c.peak = max(c.peak, c.live)
	return c.Accelerator.Alloc(shape...)
}

func (c *liveAcc) Free(t toolbox.Tensor) {
	c.live -= tensor.Size(t.Shape())
	c.Accelerator.Free(t)
}

// TestInferFreesSizesNoLongerNeeded checks that a graph whose activations
// grow, as an image decoder's do, doesn't keep tensors of every size it has
// passed through, and that running it again still allocates nothing.
func TestInferFreesSizesNoLongerNeeded(t *testing.T) {
	r := rand.New(rand.NewSource(6))
	x := randParam(r, 1, 8)
	x.Trainable = false
	h, total := x, 0
	for range 6 {
		// Two nodes of each size, so that the size is reused within it.
		h = Activate(1, Concat(0, h, h))
		total += 2 * tensor.Size(h.Shape)
	}
	roots := []*Value{h}
	defer Free(roots)
	acc := &liveAcc{Accelerator: simdops.Accelerator{}}
	inf := NewInferrer(acc)
	defer inf.Close()
	if err := inf.Infer(roots); err != nil {
		t.Fatal(err)
	}
	// At the last step, the input (256 elements), its concatenation and the
	// output (512 each) are live, besides x.  Without freeing, everything
	// (2032 elements) would be.
	final := tensor.Size(h.Shape)
	t.Logf("peak %d elements, final size %d, all intermediates %d", acc.peak, final, total)
	if limit := 3*final + 8; acc.peak > limit {
		t.Errorf("peak %d elements, want at most %d", acc.peak, limit)
	}
	// Running it again starts with the last step's tensors pooled, so the
	// early steps run alongside them, but it's still bounded.
	acc.peak = acc.live
	if err := inf.Infer(roots); err != nil {
		t.Fatal(err)
	}
	t.Logf("second Infer: peak %d elements", acc.peak)
	if limit := 3*final + 8; acc.peak > limit {
		t.Errorf("second Infer: peak %d elements, want at most %d", acc.peak, limit)
	}
}

// TestConcrete8 checks 8-bit weights in a graph, swapped with Set8, against
// the same values in F32.
func TestConcrete8(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			r := rand.New(rand.NewSource(7))
			const in, out = 6, 5
			x, b := randParam(r, 2, in), randParam(r, out)
			x.Trainable, b.Trainable = false, false
			random := func() []uint8 {
				bits := make([]uint8, out*in)
				for i := range bits {
					bits[i] = uint8(r.Intn(2))<<7 | uint8(r.Intn(0x48))
				}
				return bits
			}
			first := random()
			w := Concrete8(first, out, in)
			y := Linear(x, w, b)
			defer Free([]*Value{y})
			for i, bits := range [][]uint8{first, random()} {
				if i > 0 {
					if err := w.Set8(acc, bits); err != nil {
						t.Fatal(err)
					}
				}
				wide := array.MakeAF32(out, in)
				array.F8E4M3ToF32(wide.V, bits)
				want := Linear(x, Concrete(wide), b)
				if err := Infer(acc, []*Value{y, want}); err != nil {
					t.Fatal(err)
				}
				if got, want := get(t, y).V, get(t, want).V; !slices.Equal(got, want) {
					t.Errorf("weights %d: y = %v, want %v", i, got, want)
				}
			}
			if err := b.Set8(acc, make([]uint8, out)); err == nil {
				t.Error("Set8 on an F32 value succeeded")
			}
		})
	}
}

// TestReleaseAndZeros checks that Release frees only the nodes it's given,
// and that a Zeros node is zeros, and keeps what's Set into it.
func TestReleaseAndZeros(t *testing.T) {
	acc := simdops.Accelerator{}
	z := Zeros(3)
	w := Concrete(&array.AF32{V: []float32{1, 2, 3}, Shape: []int{3}})
	y := Add(w, z)
	if err := ForwardEvaluate(acc, []*Value{y}); err != nil {
		t.Fatal(err)
	}
	if got := get(t, y).V; got[2] != 3 {
		t.Errorf("w + zeros = %v, want [1 2 3]", got)
	}
	Release(y)
	if y.Y != nil || w.Y == nil || z.Y == nil {
		t.Errorf("after Release(y), allocated y, w, z: %v, %v, %v", y.Y != nil, w.Y != nil, z.Y != nil)
	}
	if err := z.Set(acc, &array.AF32{V: []float32{1, 1, 1}, Shape: []int{3}}); err != nil {
		t.Fatal(err)
	}
	if err := ForwardEvaluate(acc, []*Value{y}); err != nil {
		t.Fatal(err)
	}
	if got := get(t, y).V; got[2] != 4 {
		t.Errorf("w + ones = %v, want [2 3 4]", got)
	}
}

// TestPermuteOfSingletonAxesIsReshape checks that a permute that only moves
// axes of length 1 becomes a reshape, and one that doesn't stays a permute.
func TestPermuteOfSingletonAxesIsReshape(t *testing.T) {
	x := Concrete(array.MakeAF32(2, 1, 3, 1))
	for _, c := range []struct {
		perm []int
		op   OpType
	}{
		{[]int{1, 0, 2, 3}, OpReshape},
		{[]int{0, 2, 1, 3}, OpReshape},
		{[]int{3, 0, 1, 2}, OpReshape},
		{[]int{2, 1, 0, 3}, OpPermute},
	} {
		if got := Permute(x, c.perm...); got.Op != c.op {
			t.Errorf("Permute(%v, %v) is op %v, want %v", x.Shape, c.perm, got.Op, c.op)
		}
	}
}
