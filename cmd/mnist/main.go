// Command mnist implements training an inference on the MNIST dataset.
//
// To train: `go run ./cmd/mnist train --data-file=cmd/mnist/data/mnist.npz`
//
// To infer: `go run ./cmd/mnist infer --weights=mnist-out.safetensors --image=cmd/mnist/data/five.png`
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand"
	"os"
	"runtime/pprof"
	"time"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/simdops"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
	"github.com/chewxy/math32"
	"github.com/google/subcommands"
	"github.com/sbinet/npyio/npz"
)

func main() {
	subcommands.Register(subcommands.HelpCommand(), "")
	subcommands.Register(subcommands.FlagsCommand(), "")
	subcommands.Register(subcommands.CommandsCommand(), "")

	subcommands.Register(&TrainCommand{}, "")
	subcommands.Register(&InferCommand{}, "")

	flag.Parse()
	ctx := context.Background()
	os.Exit(int(subcommands.Execute(ctx)))
}

type TrainCommand struct {
	dataFile string

	fromCheckpointFile string
	outputWeightFile   string

	accelerator string

	cpuProfileFile string
}

var _ subcommands.Command = (*TrainCommand)(nil)

func (*TrainCommand) Name() string {
	return "train"
}

func (*TrainCommand) Synopsis() string {
	return "Train the model"
}

func (*TrainCommand) Usage() string {
	return ``
}

func (c *TrainCommand) SetFlags(f *flag.FlagSet) {
	f.StringVar(&c.dataFile, "data-file", "mnist.npz", "Path to the mnist.npz input file")
	f.StringVar(&c.fromCheckpointFile, "from-checkpoint", "", "Path to initial weights to load for training")
	f.StringVar(&c.outputWeightFile, "output-weight-file", "mnist-out.safetensors", "Path to save trained weights (safetensors format)")

	f.StringVar(&c.accelerator, "accelerator", "simd", "Where to run the heavy math: \"simd\" (CPU) or \"wgpu\" (GPU)")

	f.StringVar(&c.cpuProfileFile, "cpu-profile", "", "Write a CPU profile")
}

func (c *TrainCommand) Execute(ctx context.Context, f *flag.FlagSet, _ ...interface{}) subcommands.ExitStatus {
	if err := c.executeErr(ctx); err != nil {
		log.Printf("Error: %v", err)
		return subcommands.ExitFailure
	}
	return subcommands.ExitSuccess
}

func (c *TrainCommand) executeErr(ctx context.Context) error {
	if c.cpuProfileFile != "" {
		f, err := os.Create(c.cpuProfileFile)
		if err != nil {
			return fmt.Errorf("while creating CPU profile file: %w", err)
		}
		defer f.Close()
		if err := pprof.StartCPUProfile(f); err != nil {
			return fmt.Errorf("while starting CPU profile: %w", err)
		}
		defer pprof.StopCPUProfile()
	}

	var acc toolbox.Accelerator
	switch c.accelerator {
	case "simd":
		acc = simdops.Accelerator{}
	case "wgpu":
		wacc, err := wgpuops.NewAccelerator(nil)
		if err != nil {
			return fmt.Errorf("while initializing wgpu accelerator: %w", err)
		}
		defer wacc.Close()
		log.Printf("Using GPU adapter %q", wacc.AdapterInfo().Name)
		acc = wacc
	default:
		return fmt.Errorf("unknown accelerator %q; want \"simd\" or \"wgpu\"", c.accelerator)
	}

	xTrain, yTrain, xTest, yTest, err := loadMNIST(c.dataFile)
	if err != nil {
		return fmt.Errorf("while loading MNIST data set: %w", err)
	}

	// Group training data into batches, discarding the last
	// partially-full batch.
	batchSize := 2048
	xs := []*array.AF32{}
	ys := []*array.AF32{}

	sliceStart := 0
	for sliceStart < xTrain.Shape[0] {
		x := array.MakeAF32(batchSize, xTrain.Shape[1])
		y := array.MakeAF32(batchSize)
		for k := 0; k < batchSize; k++ {
			for j := 0; j < xTrain.Shape[1]; j++ {
				x.Set2(k, j, xTrain.At2((sliceStart+k)%xTrain.Shape[0], j))
			}
			y.Set1(k, yTrain.At1((sliceStart+k)%xTrain.Shape[0]))
		}
		xs = append(xs, x)
		ys = append(ys, y)

		sliceStart += batchSize
	}

	log.Printf("Data loaded and batched into %d batches", len(xs))

	r := rand.New(rand.NewSource(12345))

	net := &toolbox.Network{
		LossFunction: toolbox.SparseCategoricalCrossEntropyFromLogits,
		Layers: []*toolbox.Layer{
			toolbox.MakeDense(toolbox.ReLU, 28*28, 256, r),
			toolbox.MakeDense(toolbox.ReLU, 256, 256, r),
			toolbox.MakeDense(toolbox.Linear, 256, 10, r),
		},
	}

	// TODO: Use 4 threads instead of 1 thread
	aep := net.MakeAdamParameters(acc, 0.01, batchSize)

	if c.fromCheckpointFile != "" {
		if err := c.loadCheckpoint(net, aep); err != nil {
			return fmt.Errorf("while loading initial checkpoint: %w", err)
		}
	}

	for epoch := 0; epoch < 5; epoch++ {
		for batch := 0; batch < len(xs); batch++ {
			if err := net.AdamStep(xs[batch], ys[batch], aep); err != nil {
				return fmt.Errorf("while running Adam step: %w", err)
			}
		}

		// Shuffle batches so we present them in a different order in the next epoch.
		r.Shuffle(len(xs), func(i, j int) {
			xs[i], xs[j] = xs[j], xs[i]
			ys[i], ys[j] = ys[j], ys[i]
		})

		if err := c.writeCheckpoint(net, aep); err != nil {
			return fmt.Errorf("while writing checkpoint: %w", err)
		}

		checkStart := time.Now()

		// Check performance on the train data set
		trainPred, err := applyInBatches(acc, net, xTrain, batchSize)
		if err != nil {
			return fmt.Errorf("while evaluating training set: %w", err)
		}
		numCorrectTrain := 0
		for k := 0; k < trainPred.Shape[0]; k++ {
			digit := 0
			score := math32.Inf(-1)
			for i := 0; i < 10; i++ {
				if trainPred.At2(k, i) > score {
					digit = i
					score = trainPred.At2(k, i)
				}
			}

			if float32(digit) == yTrain.At1(k) {
				numCorrectTrain++
			}
		}
		trainPercent := float32(numCorrectTrain) / float32(yTrain.Shape[0]) * float32(100)

		// Check performance on the test data set.
		testPred, err := applyInBatches(acc, net, xTest, batchSize)
		if err != nil {
			return fmt.Errorf("while evaluating test set: %w", err)
		}
		numCorrectTest := 0
		for k := 0; k < testPred.Shape[0]; k++ {
			digit := 0
			score := math32.Inf(-1)
			for i := 0; i < 10; i++ {
				if testPred.At2(k, i) > score {
					digit = i
					score = testPred.At2(k, i)
				}
			}

			if float32(digit) == yTest.At1(k) {
				numCorrectTest++
			}
		}
		testPercent := float32(numCorrectTest) / float32(yTest.Shape[0]) * float32(100)

		checkElapsed := time.Since(checkStart)

		log.Printf("epoch %d training-loss=%f training-pct=%.1f testing-loss=%f testing-pct=%.1f",
			epoch,
			net.Loss(yTrain, trainPred, xTrain.Shape[0]),
			trainPercent,
			net.Loss(yTest, testPred, xTest.Shape[0]),
			testPercent,
		)
		log.Printf("epoch %d timings overall=%.1f forward=%.1f loss=%.1f backprop=%.1f momentvectors=%.1f weightupdate=%.1f check=%.1f",
			epoch,
			aep.Timings.Overall.Seconds()+checkElapsed.Seconds(),
			aep.Timings.Forward.Seconds(),
			aep.Timings.Loss.Seconds(),
			aep.Timings.Backpropagation.Seconds(),
			aep.Timings.MomentVectors.Seconds(),
			aep.Timings.WeightUpdate.Seconds(),
			checkElapsed.Seconds(),
		)
		aep.Timings.Reset()
	}

	return nil
}

// applyInBatches runs net on x, batchSize rows at a time, and returns the
// concatenated predictions.  Splitting the input keeps each accelerator call
// within device limits (wgpu storage buffer bindings default to 128 MiB, which
// the full MNIST training set exceeds).
func applyInBatches(acc toolbox.Accelerator, net *toolbox.Network, x *array.AF32, batchSize int) (*array.AF32, error) {
	numRows, inputSize := x.Shape[0], x.Shape[1]
	var out *array.AF32
	for start := 0; start < numRows; start += batchSize {
		n := min(batchSize, numRows-start)
		chunk := &array.AF32{V: x.V[start*inputSize : (start+n)*inputSize], Shape: []int{n, inputSize}}
		pred, err := net.Apply(acc, chunk)
		if err != nil {
			return nil, err
		}
		if out == nil {
			out = array.MakeAF32(numRows, pred.Shape[1])
		}
		copy(out.V[start*pred.Shape[1]:], pred.V)
	}
	return out, nil
}

func (c *TrainCommand) loadCheckpoint(net *toolbox.Network, aep *toolbox.AdamEvaluationParameters) error {
	f, err := os.Open(c.fromCheckpointFile)
	if err != nil {
		return fmt.Errorf("while opening checkpoint file: %w", err)
	}
	defer f.Close()

	tensors, err := array.ReadSafeTensors(f)
	if err != nil {
		return fmt.Errorf("while reading checkpoint tensors: %w", err)
	}

	if err := net.LoadTensors(tensors); err != nil {
		return fmt.Errorf("while restoring network: %w", err)
	}
	if err := aep.LoadTensors(tensors); err != nil {
		return fmt.Errorf("while restoring Adam: %w", err)
	}

	return nil
}

func (c *TrainCommand) writeCheckpoint(net *toolbox.Network, aep *toolbox.AdamEvaluationParameters) error {
	f, err := os.Create(c.outputWeightFile)
	if err != nil {
		return fmt.Errorf("while creating checkpoint file: %w", err)
	}
	defer f.Close()

	tensors := map[string]*array.AF32{}

	net.DumpTensors(tensors)
	aep.DumpTensors(tensors)

	if err := array.WriteSafeTensors(f, tensors); err != nil {
		return fmt.Errorf("while writing checkpoint tensors: %w", err)
	}

	return nil
}

func loadMNIST(path string) (xTrain, yTrain, xTest, yTest *array.AF32, err error) {
	r, err := npz.Open(path)
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("while opening mnist data file: %w", err)
	}
	defer r.Close()

	// It seems like even though the npy format supports specifying a Fortran
	// layout, numpy will always write C-style layouts (row-major / last index
	// stored contiguously.)

	// The MNIST data set is of 28x28 images.  We will return them all in an
	// array of shape (batchSize, 28*28).

	xTrain, err = loadImages(r, "x_train.npy")
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("while reading x_train.npy: %w", err)
	}

	yTrain, err = loadLabels(r, "y_train.npy")
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("while reading y_train.npy: %w", err)
	}

	xTest, err = loadImages(r, "x_test.npy")
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("while reading x_test.npy: %w", err)
	}

	yTest, err = loadLabels(r, "y_test.npy")
	if err != nil {
		return nil, nil, nil, nil, fmt.Errorf("while reading y_test.npy: %w", err)
	}

	return xTrain, yTrain, xTest, yTest, nil
}

func loadImages(r *npz.Reader, name string) (*array.AF32, error) {
	header := r.Header(name)

	var raw []uint8
	if err := r.Read(name, &raw); err != nil {
		return nil, fmt.Errorf("while reading uint8 array")
	}

	result := array.MakeAF32(header.Descr.Shape[0], header.Descr.Shape[1]*header.Descr.Shape[2])
	for i := 0; i < len(raw); i++ {
		result.V[i] = float32(raw[i]) / float32(255)
	}

	return result, nil
}

func loadLabels(r *npz.Reader, name string) (*array.AF32, error) {
	header := r.Header(name)

	var raw []uint8
	if err := r.Read(name, &raw); err != nil {
		return nil, fmt.Errorf("while reading uint8 array")
	}

	result := array.MakeAF32(header.Descr.Shape[0])
	for i := 0; i < len(raw); i++ {
		result.V[i] = float32(raw[i])
	}

	return result, nil
}
