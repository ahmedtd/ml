package autograd

import (
	"fmt"
	"slices"

	"github.com/ahmedtd/ml/toolbox"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// AddRows constructs an OpAddRows node, which adds rows into x in place, each
// time it's evaluated, and is x afterward: so a key/value cache can take a
// token's keys and values, and be attended to, without being copied.
//
// It sees x, (..., D), as a matrix with rows of D elements, and adds
// rows[k], (ids.Shape..., D), to row ids[k] of it.  (That's an addition, and
// takes the rows as data, because that's what
// toolbox.Accelerator.EmbeddingBackpropDjdw does.  Rows that are zero take
// the values added.)
//
// x must be a leaf, and nothing else in the graph may read it.  The node
// can't be a root, and is only for Infer.
func AddRows(x, ids, rows *Value) *Value {
	if x.Op != OpConcrete {
		panic("AddRows: x must be a leaf")
	}
	if len(x.Shape) == 0 || !slices.Equal(rows.Shape, append(slices.Clone(ids.Shape), x.Shape[len(x.Shape)-1])) {
		panic(fmt.Sprintf("AddRows: inconsistent shapes x %v, ids %v, rows %v", x.Shape, ids.Shape, rows.Shape))
	}
	return &Value{
		Op:    OpAddRows,
		X:     []*Value{x, ids, rows},
		Shape: slices.Clone(x.Shape),
	}
}

// addRows evaluates an OpAddRows node, leaving it with x's tensor.
func addRows(acc toolbox.Accelerator, cur *Value) error {
	x, ids, rows := cur.X[0], cur.X[1], cur.X[2]
	if x.borrowed {
		return fmt.Errorf("x's tensor is borrowed")
	}
	D := x.Shape[len(x.Shape)-1]
	if D == 0 {
		return fmt.Errorf("x's rows are empty")
	}
	// Reshaping copies nothing, but gives x a new Tensor.
	m, err := acc.Reshape(x.Y, tensor.Size(x.Shape)/D, D)
	if err != nil {
		return err
	}
	x.Y = m
	addErr := acc.EmbeddingBackpropDjdw(ids.Y, rows.Y, m)
	if m, err = acc.Reshape(m, x.Shape...); err != nil {
		return err
	}
	x.Y = m
	if addErr != nil {
		return addErr
	}
	cur.acc, cur.Y = acc, m
	return nil
}
