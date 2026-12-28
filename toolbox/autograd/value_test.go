package autograd

import (
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/tensor"
	"github.com/ahmedtd/ml/toolbox/vkops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

// testAccelerators returns every toolbox.Accelerator implementation that can
// run in this environment, keyed by name.
func testAccelerators(t testing.TB) map[string]toolbox.Accelerator {
	t.Helper()
	accs := map[string]toolbox.Accelerator{
		"simd": simdops.Accelerator{},
	}
	wacc, err := wgpuops.NewAccelerator(nil)
	if errors.Is(err, wgpuops.ErrNoAdapter) {
		t.Logf("Skipping wgpu accelerator: %v", err)
	} else if err != nil {
		t.Fatalf("wgpuops.NewAccelerator: %v", err)
	} else {
		t.Cleanup(wacc.Close)
		accs["wgpu"] = wacc
	}
	vacc, err := vkops.NewAccelerator(nil)
	if errors.Is(err, vkops.ErrNoDevice) {
		t.Logf("Skipping Vulkan accelerator: %v", err)
	} else if err != nil {
		t.Fatalf("vkops.NewAccelerator: %v", err)
	} else {
		t.Cleanup(vacc.Close)
		accs["vulkan"] = vacc
	}
	for _, open := range platformAccelerators {
		if name, acc := open(t); acc != nil {
			accs[name] = acc
		}
	}
	return accs
}

// platformAccelerators open the accelerators that only build on some
// platforms (see accelerator_metal_test.go), returning a nil Accelerator if
// there's no device.
var platformAccelerators []func(t testing.TB) (string, toolbox.Accelerator)

// checkTopologicalOrder verifies that order contains every node reachable from
// roots exactly once, and that each node comes before all of its inputs.
func checkTopologicalOrder(t *testing.T, roots, order []*Value) {
	t.Helper()

	pos := map[*Value]int{}
	for i, v := range order {
		if _, dup := pos[v]; dup {
			t.Fatalf("node %p (op %v) appears more than once in the order", v, v.Op)
		}
		pos[v] = i
	}

	reachable := map[*Value]bool{}
	var walk func(v *Value)
	walk = func(v *Value) {
		if reachable[v] {
			return
		}
		reachable[v] = true
		for _, inp := range v.X {
			walk(inp)
		}
	}
	for _, r := range roots {
		walk(r)
	}
	if len(reachable) != len(order) {
		t.Fatalf("order has %d nodes, but %d are reachable", len(order), len(reachable))
	}

	for v := range reachable {
		p, ok := pos[v]
		if !ok {
			t.Fatalf("reachable node %p (op %v) missing from the order", v, v.Op)
		}
		for _, inp := range v.X {
			if pos[inp] <= p {
				t.Fatalf("node %p (op %v) at position %d comes before its consumer %p (op %v) at position %d", inp, inp.Op, pos[inp], v, v.Op, p)
			}
		}
	}
}

func TestTopologicalSort(t *testing.T) {
	r := rand.New(rand.NewSource(1))

	// out = ReLU(x) + x.  x is consumed both directly and via ReLU.
	x := Concrete(array.MakeAF32(2, 3))
	shared := Add(ReLUValue(x), x)

	// Diamond: two dense layers reading the same input, summed.
	x2 := Concrete(array.MakeAF32(4, 5))
	d1, _, _ := DenseLayer(5, 3, x2, r)
	d2, _, _ := DenseLayer(5, 3, x2, r)
	diamond := Add(ReLUValue(d1), d2)

	// A small MLP, like cmd/mnistautograd builds.
	x3 := Concrete(array.MakeAF32(4, 6))
	y1, _, _ := DenseLayer(6, 5, x3, r)
	y2, _, _ := DenseLayer(5, 2, ReLUValue(y1), r)

	cases := map[string][]*Value{
		"shared input":   {shared},
		"diamond":        {diamond},
		"mlp":            {y2},
		"multiple roots": {shared, diamond, y2},
		"overlapping roots": {
			diamond, d1, x2,
		},
	}
	for name, roots := range cases {
		t.Run(name, func(t *testing.T) {
			// Note: deliberately not calling Number, which the sort must not
			// depend on.
			checkTopologicalOrder(t, roots, TopologicalSort(roots))
		})
	}
}

func TestTopologicalSortCycle(t *testing.T) {
	a := Concrete(array.MakeAF32(2, 2))
	b := Add(a, a)
	c := ReLUValue(b)
	b.X[1] = c // b -> c -> b

	defer func() {
		if recover() == nil {
			t.Errorf("TopologicalSort did not panic on a cycle")
		}
	}()
	TopologicalSort([]*Value{c})
}

func TestNumber(t *testing.T) {
	x := Concrete(array.MakeAF32(2, 3))
	relu := ReLUValue(x)
	out := Add(relu, x)
	Number([]*Value{out})

	ids := map[int]bool{}
	for _, v := range []*Value{x, relu, out} {
		if v.ID < 1 || v.ID > 3 || ids[v.ID] {
			t.Fatalf("got IDs x=%d relu=%d out=%d, want a permutation of 1..3", x.ID, relu.ID, out.ID)
		}
		ids[v.ID] = true
	}
	if !(x.ID < relu.ID && relu.ID < out.ID) {
		t.Errorf("got IDs x=%d relu=%d out=%d, want them in forward evaluation order", x.ID, relu.ID, out.ID)
	}
}

// TestSharedInputGradient evaluates out = ReLU(x) + x, where x feeds out along
// two paths, and checks the value and the gradient dout/dx = ReLU'(x) + 1.
func TestSharedInputGradient(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			xv := array.MakeAF32(2, 3)
			copy(xv.V, []float32{-2, -0.5, 0.25, 1, 3, -1})
			x := Concrete(xv)
			x.RequiresGrad = true
			out := Add(ReLUValue(x), x)
			roots := []*Value{out}

			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			outY := get(t, out)
			for i, v := range xv.V {
				want := max(v, 0) + v
				if outY.V[i] != want {
					t.Errorf("out.Y.V[%d] = %v, want %v", i, outY.V[i], want)
				}
			}

			// Run backprop twice to check that gradients from the previous
			// pass are cleared rather than accumulated.
			for pass := range 2 {
				setGrad(t, acc, out, constant(len(xv.V), 1))
				if err := Backpropagate(acc, roots); err != nil {
					t.Fatalf("Backpropagate: %v", err)
				}
				xGrad := grad(t, x)
				for i, v := range xv.V {
					want := float32(1)
					if v > 0 {
						want = 2
					}
					if xGrad.V[i] != want {
						t.Errorf("pass %d: x.DJDY.V[%d] = %v for x = %v, want %v", pass, i, xGrad.V[i], v, want)
					}
				}
			}
		})
	}
}

// TestDenseGradients checks forward evaluation and backprop through dense
// layers against a float64 reference, on the graph
//
//	out = ReLU(x * transpose(w1) + b1) + (x * transpose(w2) + b2)
//
// in which x feeds two dense layers, so its gradient has two contributions.
// The loss is taken to be sum(c ⊙ out) for a fixed random c, so dJ/dout = c.
func TestDenseGradients(t *testing.T) {
	const batchSize, inputSize, outputSize = 5, 7, 3

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			xv := array.MakeAF32(batchSize, inputSize)
			for i := range xv.V {
				xv.V[i] = r.Float32()*2 - 1
			}
			x := Concrete(xv)
			x.RequiresGrad = true
			z1, w1, b1 := DenseLayer(inputSize, outputSize, x, r)
			z2, w2, b2 := DenseLayer(inputSize, outputSize, x, r)
			for _, b := range []*Value{b1, b2} {
				for i := range b.Init.V {
					b.Init.V[i] = r.Float32()*2 - 1
				}
			}
			out := Add(ReLUValue(z1), z2)
			roots := []*Value{out}

			if err := ForwardEvaluate(acc, roots); err != nil {
				t.Fatalf("ForwardEvaluate: %v", err)
			}
			c := array.MakeAF32(batchSize, outputSize)
			for i := range c.V {
				c.V[i] = r.Float32()*2 - 1
			}
			setGrad(t, acc, out, c.V)
			if err := Backpropagate(acc, roots); err != nil {
				t.Fatalf("Backpropagate: %v", err)
			}

			// float64 reference, from the initial values (which the graph
			// was allocated with, and which nothing has changed).
			dense := func(w, b *Value, k, i int) float64 {
				z := float64(b.Init.V[i])
				for j := range inputSize {
					z += float64(w.Init.At2(i, j)) * float64(xv.At2(k, j))
				}
				return z
			}
			wantOut := make([]float64, batchSize*outputSize)
			g1 := make([]float64, batchSize*outputSize) // dJ/dz1
			g2 := make([]float64, batchSize*outputSize) // dJ/dz2
			for k := range batchSize {
				for i := range outputSize {
					idx := k*outputSize + i
					zz1 := dense(w1, b1, k, i)
					wantOut[idx] = max(zz1, 0) + dense(w2, b2, k, i)
					if zz1 > 0 {
						g1[idx] = float64(c.V[idx])
					}
					g2[idx] = float64(c.V[idx])
				}
			}
			wantDJDX := make([]float64, batchSize*inputSize)
			for k := range batchSize {
				for j := range inputSize {
					for i := range outputSize {
						wantDJDX[k*inputSize+j] += g1[k*outputSize+i]*float64(w1.Init.At2(i, j)) + g2[k*outputSize+i]*float64(w2.Init.At2(i, j))
					}
				}
			}
			wantDJDW := func(g []float64) []float64 {
				out := make([]float64, outputSize*inputSize)
				for i := range outputSize {
					for j := range inputSize {
						for k := range batchSize {
							out[i*inputSize+j] += g[k*outputSize+i] * float64(xv.At2(k, j))
						}
					}
				}
				return out
			}
			wantDJDB := func(g []float64) []float64 {
				out := make([]float64, outputSize)
				for i := range outputSize {
					for k := range batchSize {
						out[i] += g[k*outputSize+i]
					}
				}
				return out
			}

			for _, check := range []struct {
				name string
				got  *array.AF32
				want []float64
			}{
				{"out.Y", get(t, out), wantOut},
				{"x.DJDY", grad(t, x), wantDJDX},
				{"w1.DJDY", grad(t, w1), wantDJDW(g1)},
				{"w2.DJDY", grad(t, w2), wantDJDW(g2)},
				{"b1.DJDY", grad(t, b1), wantDJDB(g1)},
				{"b2.DJDY", grad(t, b2), wantDJDB(g2)},
			} {
				if len(check.got.V) != len(check.want) {
					t.Fatalf("%s has %d elements, want %d", check.name, len(check.got.V), len(check.want))
				}
				for i := range check.want {
					if math.Abs(float64(check.got.V[i])-check.want[i]) > 1e-5 {
						t.Errorf("%s.V[%d] = %v, want %v", check.name, i, check.got.V[i], check.want[i])
					}
				}
			}
		})
	}
}

// TestBackpropagateSkipsUnneededGradients checks that Backpropagate only
// computes gradients that lead to something trainable or requested.
func TestBackpropagateSkipsUnneededGradients(t *testing.T) {
	acc := simdops.Accelerator{}
	r := rand.New(rand.NewSource(1))

	xv := array.MakeAF32(3, 4)
	for i := range xv.V {
		xv.V[i] = r.Float32()*2 - 1
	}
	x := Concrete(xv)
	z, w1, b1 := DenseLayer(4, 5, x, r)
	h := ReLUValue(z)
	// A side branch with no parameters: c is a constant added to h.
	c := Concrete(array.MakeAF32(3, 5))
	out, w2, _ := DenseLayer(5, 2, Add(h, c), r)
	roots := []*Value{out}

	if err := ForwardEvaluate(acc, roots); err != nil {
		t.Fatalf("ForwardEvaluate: %v", err)
	}

	// Mark the unneeded gradients with a sentinel, to detect writes.
	const sentinel = 42
	for _, v := range []*Value{x, c} {
		setGrad(t, acc, v, constant(tensor.Size(v.Shape), sentinel))
	}

	setGrad(t, acc, out, constant(tensor.Size(out.Shape), 1))
	if err := Backpropagate(acc, roots); err != nil {
		t.Fatalf("Backpropagate: %v", err)
	}

	for name, v := range map[string]*Value{"x": x, "c": c} {
		for i, g := range grad(t, v).V {
			if g != sentinel {
				t.Fatalf("%s.DJDY.V[%d] = %v; expected it to be left alone", name, i, g)
			}
		}
	}

	// The parameters' gradients must still be computed.
	for name, v := range map[string]*Value{"w1": w1, "b1": b1, "w2": w2} {
		nonzero := false
		for _, g := range grad(t, v).V {
			if g != 0 {
				nonzero = true
			}
		}
		if !nonzero {
			t.Errorf("%s.DJDY is all zero; expected a gradient", name)
		}
	}
}

func TestBorrow(t *testing.T) {
	for name, acc := range testAccelerators(t) {
		t.Run(name, func(t *testing.T) {
			x := Zeros(2)
			y := Add(x, Concrete(&array.AF32{Shape: []int{2}, V: []float32{10, 20}}))
			in := NewInferrer(acc)
			defer in.Close()
			got := array.MakeAF32(2)
			for _, v := range [][]float32{{1, 2}, {3, 4}} {
				owned, err := acc.Alloc(2)
				if err != nil {
					t.Fatal(err)
				}
				if err := acc.Upload(owned, &array.AF32{Shape: []int{2}, V: v}); err != nil {
					t.Fatal(err)
				}
				if err := x.Borrow(acc, owned); err != nil {
					t.Fatal(err)
				}
				if err := in.Infer([]*Value{y}); err != nil {
					t.Fatal(err)
				}
				if err := y.Get(got); err != nil {
					t.Fatal(err)
				}
				if got.V[0] != v[0]+10 || got.V[1] != v[1]+20 {
					t.Errorf("with %v, got %v", v, got.V)
				}
				Release(x) // mustn't free owned
				if err := acc.Upload(owned, &array.AF32{Shape: []int{2}, V: v}); err != nil {
					t.Fatalf("the borrowed tensor was freed: %v", err)
				}
				acc.Free(owned)
			}
			Release(y)
			wrong, err := acc.Alloc(3)
			if err != nil {
				t.Fatal(err)
			}
			defer acc.Free(wrong)
			if err := Zeros(2).Borrow(acc, wrong); err == nil {
				t.Error("Borrow took a tensor of the wrong shape")
			}
		})
	}
}
