package autograd

import (
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
)

// BenchmarkMNISTStep times one Adam training step of the cmd/mnist dense
// network (784 -> 256 ReLU -> 256 ReLU -> 10) on a 2048-sample batch, for
// each available accelerator.  Each step uploads the batch and labels, as
// training on a stream of batches would.  The steps run asynchronously on the
// GPU, so a final download waits for them to finish.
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
			labels, err := acc.Alloc(batchSize)
			if err != nil {
				b.Fatal(err)
			}
			adam := NewAdam(0.01)
			for b.Loop() {
				if err := x0.Set(acc, x); err != nil {
					b.Fatal(err)
				}
				if err := acc.Upload(labels, y); err != nil {
					b.Fatal(err)
				}
				if err := ForwardEvaluate(acc, roots); err != nil {
					b.Fatal(err)
				}
				if err := acc.SparseCategoricalCrossEntropyLossGradient(labels, out.Y, out.DJDY); err != nil {
					b.Fatal(err)
				}
				if err := Backpropagate(acc, roots); err != nil {
					b.Fatal(err)
				}
				if err := adam.Step(acc, roots); err != nil {
					b.Fatal(err)
				}
			}
			get(b, out)
		})
	}
}
