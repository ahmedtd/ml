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

	"github.com/ahmedtd/ml/toolbox"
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

	xTrain, yTrain, xTest, yTest, err := loadMNIST(c.dataFile)
	if err != nil {
		return fmt.Errorf("while loading MNIST data set: %w", err)
	}

	// Group training data into batches, discarding the last
	// partially-full batch.
	batchSize := 2048
	xs := []*toolbox.AF32{}
	ys := []*toolbox.AF32{}

	sliceStart := 0
	for sliceStart < xTrain.Shape[0] {
		x := toolbox.MakeAF32(batchSize, xTrain.Shape[1])
		y := toolbox.MakeAF32(batchSize)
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

	x0 := toolbox.Concrete(toolbox.MakeAF32(batchSize, xTrain.Shape[1]))
	y1, w1, b1 := toolbox.DenseLayer(28*28, 256, x0, r)
	a1 := toolbox.ReLUValue(y1)
	y2, w2, b2 := toolbox.DenseLayer(256, 256, a1, r)
	a2 := toolbox.ReLUValue(y2)
	y3, w3, b3 := toolbox.DenseLayer(256, 10, a2, r)

	// Assign unique numeric IDs
	//
	// TODO: Replace with human-readable strings, for safetensor loading.
	toolbox.Number([]*toolbox.Value{y3})

	alpha := float32(0.001)

	for epoch := 0; epoch < 5; epoch++ {
		for batch := 0; batch < len(xs); batch++ {
			x := xs[batch]
			y := ys[batch]

			// Set the graph inputs and run forward eval.
			x0.Y = x
			toolbox.ForwardEvaluate([]*toolbox.Value{y3})

			// Evaluate gradient of loss, and write it into DJDY of the top layer.
			toolbox.SparseCategoricalCrossEntropyLossGradient(y, y3.Y, y3.DJDY)

			// Push the gradient down through the evaluation graph.
			toolbox.Backpropagate([]*toolbox.Value{y3})

			// Update weight and biases at all layers
			for i := 0; i < len(w3.Y.V); i++ {
				w3.Y.V[i] -= alpha * w3.DJDY.V[i]
			}
			for i := 0; i < len(b3.Y.V); i++ {
				b3.Y.V[i] -= alpha * b3.DJDY.V[i]
			}
			for i := 0; i < len(w2.Y.V); i++ {
				w2.Y.V[i] -= alpha * w2.DJDY.V[i]
			}
			for i := 0; i < len(b2.Y.V); i++ {
				b2.Y.V[i] -= alpha * b2.DJDY.V[i]
			}
			for i := 0; i < len(w1.Y.V); i++ {
				w1.Y.V[i] -= alpha * w1.DJDY.V[i]
			}
			for i := 0; i < len(b1.Y.V); i++ {
				b1.Y.V[i] -= alpha * b1.DJDY.V[i]
			}

			// Shuffle batches so we present them in a different order in the next epoch.
			r.Shuffle(len(xs), func(i, j int) {
				xs[i], xs[j] = xs[j], xs[i]
				ys[i], ys[j] = ys[j], ys[i]
			})

			// Check performance on the train data set
			trainPred := net.Apply(xTrain)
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
			testPred := net.Apply(xTest)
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

			log.Printf("epoch %d training-loss=%f training-pct=%.1f testing-loss=%f testing-pct=%.1f",
				epoch,
				net.Loss(yTrain, trainPred, xTrain.Shape[0]),
				trainPercent,
				net.Loss(yTest, testPred, xTest.Shape[0]),
				testPercent,
			)
		}
	}

	aep := net.MakeAdamParameters(0.01, batchSize)

	for epoch := 0; epoch < 5; epoch++ {
		for batch := 0; batch < len(xs); batch++ {
			net.AdamStep(xs[batch], ys[batch], aep)
		}

	}

	return nil
}

func (c *TrainCommand) loadCheckpoint(net *toolbox.Network, aep *toolbox.AdamEvaluationParameters) error {
	f, err := os.Open(c.fromCheckpointFile)
	if err != nil {
		return fmt.Errorf("while opening checkpoint file: %w", err)
	}
	defer f.Close()

	tensors, err := toolbox.ReadSafeTensors(f)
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

	tensors := map[string]*toolbox.AF32{}

	net.DumpTensors(tensors)
	aep.DumpTensors(tensors)

	if err := toolbox.WriteSafeTensors(f, tensors); err != nil {
		return fmt.Errorf("while writing checkpoint tensors: %w", err)
	}

	return nil
}

func loadMNIST(path string) (xTrain, yTrain, xTest, yTest *toolbox.AF32, err error) {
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

func loadImages(r *npz.Reader, name string) (*toolbox.AF32, error) {
	header := r.Header(name)

	var raw []uint8
	if err := r.Read(name, &raw); err != nil {
		return nil, fmt.Errorf("while reading uint8 array")
	}

	result := toolbox.MakeAF32(header.Descr.Shape[0], header.Descr.Shape[1]*header.Descr.Shape[2])
	for i := 0; i < len(raw); i++ {
		result.V[i] = float32(raw[i]) / float32(255)
	}

	return result, nil
}

func loadLabels(r *npz.Reader, name string) (*toolbox.AF32, error) {
	header := r.Header(name)

	var raw []uint8
	if err := r.Read(name, &raw); err != nil {
		return nil, fmt.Errorf("while reading uint8 array")
	}

	result := toolbox.MakeAF32(header.Descr.Shape[0])
	for i := 0; i < len(raw); i++ {
		result.V[i] = float32(raw[i])
	}

	return result, nil
}
