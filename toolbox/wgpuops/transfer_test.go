package wgpuops

import (
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestTransferOrdering runs random sequences of uploads, clears, copies and
// kernels on a few tensors, and checks that each tensor ends up with the
// right value.  See transfer.go.
func TestTransferOrdering(t *testing.T) {
	acc := newTestAccelerator(t)
	const n = 1 << 18
	r := rand.New(rand.NewPCG(5, 6))
	var ts [4]tensor.Tensor
	for i := range ts {
		ts[i] = upload(t, acc, array.MakeAF32(n))
	}
	src, got := array.MakeAF32(n), array.MakeAF32(n)
	for range 300 {
		var want [4]float32
		var ops []string
		check := func(err error) {
			t.Helper()
			if err != nil {
				t.Fatal(err)
			}
		}
		for i := range ts {
			check(acc.Zero(ts[i]))
		}
		for range 4 + r.IntN(10) {
			i, j := r.IntN(len(ts)), r.IntN(len(ts)-1)
			if j >= i {
				j++
			}
			switch r.IntN(5) {
			case 0:
				ops = append(ops, fmt.Sprintf("zero %d", i))
				check(acc.Zero(ts[i]))
				want[i] = 0
			case 1, 2:
				want[i] = float32(1 + r.IntN(1000))
				ops = append(ops, fmt.Sprintf("upload %v to %d", want[i], i))
				for k := range src.V {
					src.V[k] = want[i]
				}
				check(acc.Upload(ts[i], src))
			case 3:
				ops = append(ops, fmt.Sprintf("copy %d to %d", i, j))
				check(acc.Copy(ts[j], ts[i]))
				want[j] = want[i]
			case 4:
				ops = append(ops, fmt.Sprintf("relu %d to %d", i, j))
				check(acc.ReLU(ts[i], ts[j]))
				want[j] = want[i]
			}
		}
		for i := range ts {
			check(acc.Download(got, ts[i]))
			for k, v := range got.V {
				if v != want[i] {
					t.Fatalf("tensor %d has %v at %d, want %v, after: %s", i, v, k, want[i], strings.Join(ops, ", "))
				}
			}
		}
	}
}
