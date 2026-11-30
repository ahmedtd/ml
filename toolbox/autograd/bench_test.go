package autograd

import (
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
)

// BenchmarkMNISTStep times one Adam training step of the cmd/mnist network
// (784 -> 256 ReLU -> 256 ReLU -> 10) on a 2048-sample batch, with toolbox's
// Network implementation and with an autograd graph, for each available
// accelerator.
func BenchmarkMNISTStep(b *testing.B) {
	const batchSize = 2048
	sizes := []int{28 * 28, 256, 256, 10}

	r := rand.New(rand.NewSource(1))
	x := array.MakeAF32(batchSize, sizes[0])
	for i := range x.V {
		x.V[i] = r.Float32()
	}
	y := array.MakeAF32(batchSize)
	for i := range y.V {
		y.V[i] = float32(r.Intn(10))
	}

	for accName, acc := range testAccelerators(b) {

		b.Run(accName+"/toolbox", func(b *testing.B) {
			r := rand.New(rand.NewSource(1))
			net := &toolbox.Network{
				LossFunction: toolbox.SparseCategoricalCrossEntropyFromLogits,
				Layers: []*toolbox.Layer{
					toolbox.MakeDense(toolbox.ReLU, sizes[0], sizes[1], r),
					toolbox.MakeDense(toolbox.ReLU, sizes[1], sizes[2], r),
					toolbox.MakeDense(toolbox.Linear, sizes[2], sizes[3], r),
				},
			}
			aep := net.MakeAdamParameters(acc, 0.01, batchSize)
			for b.Loop() {
				if err := net.AdamStep(x, y, aep); err != nil {
					b.Fatal(err)
				}
			}
		})

		b.Run(accName+"/autograd", func(b *testing.B) {
			r := rand.New(rand.NewSource(1))
			x0 := Concrete(x)
			h := x0
			for l := 0; l < 2; l++ {
				z, _, _ := DenseLayer(sizes[l], sizes[l+1], h, r)
				h = ReLUValue(z)
			}
			out, _, _ := DenseLayer(sizes[2], sizes[3], h, r)
			roots := []*Value{out}
			adam := NewAdam(0.01)
			for b.Loop() {
				if err := ForwardEvaluate(acc, roots); err != nil {
					b.Fatal(err)
				}
				toolbox.SparseCategoricalCrossEntropyLossGradient(y, out.Y, out.DJDY)
				if err := Backpropagate(acc, roots); err != nil {
					b.Fatal(err)
				}
				adam.Step(roots)
			}
		})
	}
}
