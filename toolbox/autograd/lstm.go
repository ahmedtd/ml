package autograd

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

// LSTM is one direction of an LSTM layer, as in torch.nn.LSTM, starting from
// zero states.  It's only for inference: Backpropagate fails if gradients
// are needed through it.
//   - x (Batch..., T, inputSize)
//   - wih (4H, inputSize), PyTorch's weight_ih_l0
//   - whh (4H, H), PyTorch's weight_hh_l0
//   - b (4H), the sum of PyTorch's bias_ih_l0 and bias_hh_l0, or nil for no
//     bias
//
// With reverse, it goes from the last step to the first, as PyTorch does with
// the weights whose names end in _reverse.  For a bidirectional LSTM, Concat
// both directions' results along the last axis.
//
// Result has shape (Batch..., T, H): the hidden state after each step.
func LSTM(x, wih, whh, b *Value, reverse bool) *Value {
	z := Linear(x, wih, b)
	if len(whh.Shape) != 2 {
		panic(fmt.Sprintf("LSTM: whh has shape %v, want (4H, H)", whh.Shape))
	}
	shape := append(slices.Clone(z.Shape[:len(z.Shape)-1]), whh.Shape[1])
	if _, _, _, err := tensor.CheckLSTM(z.Shape, whh.Shape, shape); err != nil {
		panic(fmt.Sprintf("LSTM: %v", err))
	}
	return &Value{
		Op:      OpLSTM,
		X:       []*Value{z, whh},
		Shape:   shape,
		Reverse: reverse,
	}
}
