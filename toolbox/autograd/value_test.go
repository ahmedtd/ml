package autograd

import (
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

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
	xv := array.MakeAF32(2, 3)
	copy(xv.V, []float32{-2, -0.5, 0.25, 1, 3, -1})
	x := Concrete(xv)
	out := Add(ReLUValue(x), x)
	roots := []*Value{out}

	ForwardEvaluate(roots)
	for i, v := range xv.V {
		want := max(v, 0) + v
		if out.Y.V[i] != want {
			t.Errorf("out.Y.V[%d] = %v, want %v", i, out.Y.V[i], want)
		}
	}

	// Run backprop twice to check that gradients from the previous pass are
	// cleared rather than accumulated.
	for pass := range 2 {
		for i := range out.DJDY.V {
			out.DJDY.V[i] = 1
		}
		Backpropagate(roots)
		for i, v := range xv.V {
			want := float32(1)
			if v > 0 {
				want = 2
			}
			if x.DJDY.V[i] != want {
				t.Errorf("pass %d: x.DJDY.V[%d] = %v for x = %v, want %v", pass, i, x.DJDY.V[i], v, want)
			}
		}
	}
}
