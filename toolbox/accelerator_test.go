package toolbox

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
)

var (
	_ Accelerator = simdops.Accelerator{}
	_ Accelerator = (*wgpuops.Accelerator)(nil)
)

// testAccelerators returns every Accelerator implementation that can run in
// this environment, keyed by name.
func testAccelerators(t *testing.T) map[string]Accelerator {
	t.Helper()
	accs := map[string]Accelerator{
		"simd": simdops.Accelerator{},
	}
	wacc, err := wgpuops.NewAccelerator(nil)
	if err != nil {
		t.Logf("Skipping wgpu accelerator: %v", err)
	} else {
		t.Cleanup(wacc.Close)
		accs["wgpu"] = wacc
	}
	return accs
}

func randAF32(r *rand.Rand, shape ...int) *array.AF32 {
	t := array.MakeAF32(shape...)
	for i := range t.V {
		t.V[i] = r.Float32()*2 - 1
	}
	return t
}

func transposed(t *array.AF32) *array.AF32 {
	out := array.MakeAF32(t.Shape[1], t.Shape[0])
	array.AF32Transpose(t, out)
	return out
}

// checkClose compares got against a float64 reference.  absSum is the sum of
// absolute values of the terms that went into each reference element;
// implementations accumulate in float32 in different orders, so the allowed
// error scales with it.
func checkClose(t *testing.T, name string, got *array.AF32, want, absSum []float64) {
	t.Helper()
	for i := range want {
		if math.Abs(float64(got.V[i])-want[i]) > 1e-5*absSum[i]+1e-6 {
			t.Fatalf("%s.V[%d] = %v, want %v", name, i, got.V[i], want[i])
		}
	}
}

// TestAcceleratorConformance checks every Accelerator implementation against
// float64 reference computations.
func TestAcceleratorConformance(t *testing.T) {
	// (batchSize, inputSize, outputSize).  Includes sizes that aren't
	// multiples of the SIMD widths (8, 32) or the GPU tile size (16).
	cases := [][3]int{
		{1, 1, 1},
		{3, 5, 7},
		{8, 32, 16},
		{33, 65, 17},
		{64, 784, 256},
	}

	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			batchSize, inputSize, outputSize := c[0], c[1], c[2]
			t.Run(fmt.Sprintf("%s/b%d_in%d_out%d", accName, batchSize, inputSize, outputSize), func(t *testing.T) {
				r := rand.New(rand.NewSource(1))
				x := randAF32(r, batchSize, inputSize)
				w := randAF32(r, outputSize, inputSize)
				b := randAF32(r, outputSize)
				djda := randAF32(r, batchSize, outputSize)
				dadz := randAF32(r, batchSize, outputSize)

				// Dense
				a := array.MakeAF32(batchSize, outputSize)
				if err := acc.Dense(w, x, b, a); err != nil {
					t.Fatalf("Dense: %v", err)
				}
				want := make([]float64, batchSize*outputSize)
				absSum := make([]float64, batchSize*outputSize)
				for k := range batchSize {
					for i := range outputSize {
						want[k*outputSize+i] = float64(b.V[i])
						absSum[k*outputSize+i] = math.Abs(float64(b.V[i]))
						for j := range inputSize {
							p := float64(w.At2(i, j)) * float64(x.At2(k, j))
							want[k*outputSize+i] += p
							absSum[k*outputSize+i] += math.Abs(p)
						}
					}
				}
				checkClose(t, "Dense", a, want, absSum)

				// ReLUActivationGradient, at the pre-activation values.
				// Include exact zeros, whose gradient is 0.
				a.V[0] = 0
				dadzOut := array.AF32CopyShape(a)
				for i := range dadzOut.V {
					dadzOut.V[i] = 42 // Must be overwritten.
				}
				if err := acc.ReLUActivationGradient(a, dadzOut); err != nil {
					t.Fatalf("ReLUActivationGradient: %v", err)
				}
				for i, v := range a.V {
					want := float32(0)
					if v > 0 {
						want = 1
					}
					if dadzOut.V[i] != want {
						t.Fatalf("ReLUActivationGradient: dadz.V[%d] = %v for z = %v, want %v", i, dadzOut.V[i], v, want)
					}
				}
				if err := acc.ReLUActivationGradient(a, array.MakeAF32(len(a.V)+1)); err == nil {
					t.Fatalf("ReLUActivationGradient accepted a mismatched dadz shape")
				}

				// ReLUActivation
				wantRelu := make([]float32, len(a.V))
				for i, v := range a.V {
					wantRelu[i] = max(v, 0)
				}
				if err := acc.ReLUActivation(a); err != nil {
					t.Fatalf("ReLUActivation: %v", err)
				}
				for i := range wantRelu {
					if a.V[i] != wantRelu[i] {
						t.Fatalf("ReLUActivation: a.V[%d] = %v, want %v", i, a.V[i], wantRelu[i])
					}
				}

				// BackpropDjdw
				djdw := array.MakeAF32(outputSize, inputSize)
				if err := acc.BackpropDjdw(transposed(x), transposed(djda), transposed(dadz), djdw); err != nil {
					t.Fatalf("BackpropDjdw: %v", err)
				}
				want = make([]float64, outputSize*inputSize)
				absSum = make([]float64, outputSize*inputSize)
				for i := range outputSize {
					for j := range inputSize {
						for k := range batchSize {
							p := float64(djda.At2(k, i)) * float64(dadz.At2(k, i)) * float64(x.At2(k, j))
							want[i*inputSize+j] += p
							absSum[i*inputSize+j] += math.Abs(p)
						}
					}
				}
				checkClose(t, "BackpropDjdw", djdw, want, absSum)

				// BackpropDjdb
				djdb := array.MakeAF32(outputSize, 1)
				if err := acc.BackpropDjdb(transposed(djda), transposed(dadz), djdb); err != nil {
					t.Fatalf("BackpropDjdb: %v", err)
				}
				want = make([]float64, outputSize)
				absSum = make([]float64, outputSize)
				for i := range outputSize {
					for k := range batchSize {
						p := float64(djda.At2(k, i)) * float64(dadz.At2(k, i))
						want[i] += p
						absSum[i] += math.Abs(p)
					}
				}
				checkClose(t, "BackpropDjdb", djdb, want, absSum)

				// BackpropDjdx
				djdx := array.MakeAF32(batchSize, inputSize)
				if err := acc.BackpropDjdx(djda, dadz, transposed(w), djdx); err != nil {
					t.Fatalf("BackpropDjdx: %v", err)
				}
				want = make([]float64, batchSize*inputSize)
				absSum = make([]float64, batchSize*inputSize)
				for k := range batchSize {
					for j := range inputSize {
						for i := range outputSize {
							p := float64(djda.At2(k, i)) * float64(dadz.At2(k, i)) * float64(w.At2(i, j))
							want[k*inputSize+j] += p
							absSum[k*inputSize+j] += math.Abs(p)
						}
					}
				}
				checkClose(t, "BackpropDjdx", djdx, want, absSum)

				// The backprop methods again, with a nil activation gradient,
				// which should be treated as all ones.  Fill the outputs with
				// garbage first, to check that they are overwritten.
				for _, out := range []*array.AF32{djdw, djdb, djdx} {
					for i := range out.V {
						out.V[i] = 42
					}
				}

				if err := acc.BackpropDjdw(transposed(x), transposed(djda), nil, djdw); err != nil {
					t.Fatalf("BackpropDjdw(nil dadzT): %v", err)
				}
				want = make([]float64, outputSize*inputSize)
				absSum = make([]float64, outputSize*inputSize)
				for i := range outputSize {
					for j := range inputSize {
						for k := range batchSize {
							p := float64(djda.At2(k, i)) * float64(x.At2(k, j))
							want[i*inputSize+j] += p
							absSum[i*inputSize+j] += math.Abs(p)
						}
					}
				}
				checkClose(t, "BackpropDjdw(nil dadzT)", djdw, want, absSum)

				if err := acc.BackpropDjdb(transposed(djda), nil, djdb); err != nil {
					t.Fatalf("BackpropDjdb(nil dadzT): %v", err)
				}
				want = make([]float64, outputSize)
				absSum = make([]float64, outputSize)
				for i := range outputSize {
					for k := range batchSize {
						p := float64(djda.At2(k, i))
						want[i] += p
						absSum[i] += math.Abs(p)
					}
				}
				checkClose(t, "BackpropDjdb(nil dadzT)", djdb, want, absSum)

				if err := acc.BackpropDjdx(djda, nil, transposed(w), djdx); err != nil {
					t.Fatalf("BackpropDjdx(nil dadz): %v", err)
				}
				want = make([]float64, batchSize*inputSize)
				absSum = make([]float64, batchSize*inputSize)
				for k := range batchSize {
					for j := range inputSize {
						for i := range outputSize {
							p := float64(djda.At2(k, i)) * float64(w.At2(i, j))
							want[k*inputSize+j] += p
							absSum[k*inputSize+j] += math.Abs(p)
						}
					}
				}
				checkClose(t, "BackpropDjdx(nil dadz)", djdx, want, absSum)
			})
		}
	}
}

// makeTestNetwork builds a small classifier with deterministic weights.
func makeTestNetwork() *Network {
	r := rand.New(rand.NewSource(42))
	return &Network{
		LossFunction: SparseCategoricalCrossEntropyFromLogits,
		Layers: []*Layer{
			MakeDense(ReLU, 20, 32, r),
			MakeDense(ReLU, 32, 16, r),
			MakeDense(Linear, 16, 4, r),
		},
	}
}

// makeTestData makes a classification problem the test network can learn: the
// label is the index of the largest of the first 4 inputs.
func makeTestData(batchSize int) (x, y *array.AF32) {
	r := rand.New(rand.NewSource(7))
	x = randAF32(r, batchSize, 20)
	y = array.MakeAF32(batchSize)
	for k := range batchSize {
		best := 0
		for i := 1; i < 4; i++ {
			if x.At2(k, i) > x.At2(k, best) {
				best = i
			}
		}
		y.V[k] = float32(best)
	}
	return x, y
}

// TestAdamLearns checks that training with each accelerator reduces the loss.
func TestAdamLearns(t *testing.T) {
	const batchSize = 64
	x, y := makeTestData(batchSize)

	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			net := makeTestNetwork()

			pred, err := net.Apply(acc, x)
			if err != nil {
				t.Fatalf("Apply: %v", err)
			}
			initialLoss := net.Loss(y, pred, batchSize)

			if err := net.Adam(acc, x, y, 0.01, 50); err != nil {
				t.Fatalf("Adam: %v", err)
			}

			pred, err = net.Apply(acc, x)
			if err != nil {
				t.Fatalf("Apply: %v", err)
			}
			finalLoss := net.Loss(y, pred, batchSize)

			t.Logf("loss %v -> %v", initialLoss, finalLoss)
			if !(finalLoss < initialLoss/2) {
				t.Errorf("loss went from %v to %v; expected it to at least halve", initialLoss, finalLoss)
			}
		})
	}
}

// TestAdamAcceleratorsAgree checks that a few Adam steps produce the same
// weights regardless of accelerator.
func TestAdamAcceleratorsAgree(t *testing.T) {
	accs := testAccelerators(t)
	if len(accs) < 2 {
		t.Skip("Need at least two accelerators to compare")
	}

	const batchSize = 64
	x, y := makeTestData(batchSize)

	nets := map[string]*Network{}
	for accName, acc := range accs {
		net := makeTestNetwork()
		aep := net.MakeAdamParameters(acc, 0.01, batchSize)
		for range 5 {
			if err := net.AdamStep(x, y, aep); err != nil {
				t.Fatalf("%s: AdamStep: %v", accName, err)
			}
		}
		nets[accName] = net
	}

	ref := nets["simd"]
	for accName, net := range nets {
		for l := range net.Layers {
			for _, p := range []struct {
				name     string
				got, ref *array.AF32
			}{
				{"W", net.Layers[l].W, ref.Layers[l].W},
				{"B", net.Layers[l].B, ref.Layers[l].B},
			} {
				for i := range p.ref.V {
					// Adam normalizes each update by the gradient's magnitude,
					// so tiny gradient differences can produce noticeably
					// different steps for weights whose gradient is near
					// zero.  Each step moves a weight by at most ~alpha, so
					// compare with a tolerance that's small relative to that.
					if math.Abs(float64(p.got.V[i]-p.ref.V[i])) > 1e-3 {
						t.Fatalf("%s: layer %d %s.V[%d] = %v, simd has %v", accName, l, p.name, i, p.got.V[i], p.ref.V[i])
					}
				}
			}
		}
	}
}

// TestCheckpointRoundTrip checks that a network written with DumpTensors and
// WriteSafeTensors can be restored with ReadSafeTensors and LoadTensors.
func TestCheckpointRoundTrip(t *testing.T) {
	const batchSize = 64
	x, y := makeTestData(batchSize)
	acc := simdops.Accelerator{}

	net := makeTestNetwork()
	if err := net.Adam(acc, x, y, 0.01, 5); err != nil {
		t.Fatalf("Adam: %v", err)
	}
	want, err := net.Apply(acc, x)
	if err != nil {
		t.Fatalf("Apply: %v", err)
	}

	tensors := map[string]*array.AF32{}
	net.DumpTensors(tensors)
	var buf bytes.Buffer
	if err := array.WriteSafeTensors(&buf, tensors); err != nil {
		t.Fatalf("WriteSafeTensors: %v", err)
	}
	readTensors, err := array.ReadSafeTensors(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("ReadSafeTensors: %v", err)
	}

	restored := makeTestNetwork()
	if err := restored.LoadTensors(readTensors); err != nil {
		t.Fatalf("LoadTensors: %v", err)
	}
	got, err := restored.Apply(acc, x)
	if err != nil {
		t.Fatalf("Apply on restored network: %v", err)
	}
	for i := range want.V {
		if got.V[i] != want.V[i] {
			t.Fatalf("restored network output.V[%d] = %v, want %v", i, got.V[i], want.V[i])
		}
	}

	// Checkpoints from older versions stored biases as (OutputSize, 1).
	for l := range net.Layers {
		key := fmt.Sprintf("net.%d.biases", l)
		readTensors[key] = array.AF32Reshape(readTensors[key], net.Layers[l].OutputSize, 1)
	}
	legacy := makeTestNetwork()
	if err := legacy.LoadTensors(readTensors); err != nil {
		t.Fatalf("LoadTensors with (OutputSize, 1) biases: %v", err)
	}
	if _, err := legacy.Apply(acc, x); err != nil {
		t.Fatalf("Apply on network with legacy biases: %v", err)
	}
}
