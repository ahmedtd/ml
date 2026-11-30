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
	"time"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/autograd"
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
	//f.StringVar(&c.fromCheckpointFile, "from-checkpoint", "", "Path to initial weights to load for training")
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

	x0 := autograd.Concrete(array.MakeAF32(batchSize, xTrain.Shape[1]))
	y1, _, _ := autograd.DenseLayer(28*28, 256, x0, r)
	a1 := autograd.ReLUValue(y1)
	y2, _, _ := autograd.DenseLayer(256, 256, a1, r)
	a2 := autograd.ReLUValue(y2)
	y3, _, _ := autograd.DenseLayer(256, 10, a2, r)

	// Assign unique numeric IDs
	//
	// TODO: Replace with human-readable strings, for safetensor loading.
	autograd.Number([]*autograd.Value{y3})

	adam := autograd.NewAdam(0.01)

	for epoch := 0; epoch < 5; epoch++ {
		trainStart := time.Now()
		for batch := 0; batch < len(xs); batch++ {
			x := xs[batch]
			y := ys[batch]

			// Set the graph inputs and run forward eval.
			x0.Y = x
			if err := autograd.ForwardEvaluate(acc, []*autograd.Value{y3}); err != nil {
				return fmt.Errorf("while evaluating network: %w", err)
			}

			// Evaluate gradient of loss, and write it into DJDY of the top layer.
			toolbox.SparseCategoricalCrossEntropyLossGradient(y, y3.Y, y3.DJDY)

			// Push the gradient down through the evaluation graph.
			if err := autograd.Backpropagate(acc, []*autograd.Value{y3}); err != nil {
				return fmt.Errorf("while backpropagating: %w", err)
			}

			// Update the weights and biases.
			adam.Step([]*autograd.Value{y3})
		}

		trainTime := time.Since(trainStart)

		// Shuffle batches so we present them in a different order in the next epoch.
		r.Shuffle(len(xs), func(i, j int) {
			xs[i], xs[j] = xs[j], xs[i]
			ys[i], ys[j] = ys[j], ys[i]
		})

		checkStart := time.Now()

		//Check performance on the train and test data sets.
		trainLoss, trainPercent, err := evaluate(acc, x0, y3, xTrain, yTrain)
		if err != nil {
			return fmt.Errorf("while evaluating on training set: %w", err)
		}
		testLoss, testPercent, err := evaluate(acc, x0, y3, xTest, yTest)
		if err != nil {
			return fmt.Errorf("while evaluating on test set: %w", err)
		}

		checkTime := time.Since(checkStart)

		log.Printf("epoch %d training-loss=%f training-pct=%.1f testing-loss=%f testing-pct=%.1f",
			epoch,
			trainLoss,
			trainPercent,
			testLoss,
			testPercent,
		)
		log.Printf("epoch %d timings total=%.3f train=%.3f check=%.3f",
			epoch,
			trainTime.Seconds()+checkTime.Seconds(),
			trainTime.Seconds(),
			checkTime.Seconds(),
		)
	}

	return nil
}

// evaluate runs the full data set (x, y) through the graph rooted at out, whose
// input is x0, and returns the average loss and the percentage of samples
// classified correctly.
//
// The graph has a fixed batch size (the first dimension of x0.Y), so the data
// set is pushed through in batch-sized chunks.  The final chunk is padded with
// zeros, and the padding rows are ignored when scoring.
func evaluate(acc toolbox.Accelerator, x0, out *autograd.Value, x, y *array.AF32) (loss float32, percent float32, err error) {
	batchSize := x0.Y.Shape[0]
	inputSize := x0.Y.Shape[1]
	outputSize := out.Y.Shape[1]
	numSamples := x.Shape[0]

	// Don't clobber whatever batch the caller had installed as the input.
	savedInput := x0.Y
	defer func() { x0.Y = savedInput }()

	chunk := array.MakeAF32(batchSize, inputSize)
	x0.Y = chunk

	numCorrect := 0
	for start := 0; start < numSamples; start += batchSize {
		n := min(batchSize, numSamples-start)

		copy(chunk.V, x.V[start*inputSize:(start+n)*inputSize])
		clear(chunk.V[n*inputSize:])

		if err := autograd.ForwardEvaluate(acc, []*autograd.Value{out}); err != nil {
			return 0, 0, err
		}

		// Only score the rows that correspond to real samples.
		pred := array.AF32Reshape(&array.AF32{V: out.Y.V[:n*outputSize]}, n, outputSize)
		labels := array.AF32Reshape(&array.AF32{V: y.V[start : start+n]}, n)

		loss += toolbox.SparseCategoricalCrossEntropyLoss(labels, pred, numSamples)

		for k := 0; k < n; k++ {
			digit := 0
			score := math32.Inf(-1)
			for i := 0; i < outputSize; i++ {
				if pred.At2(k, i) > score {
					digit = i
					score = pred.At2(k, i)
				}
			}

			if float32(digit) == labels.At1(k) {
				numCorrect++
			}
		}
	}

	percent = float32(numCorrect) / float32(numSamples) * float32(100)
	return loss, percent, nil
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
