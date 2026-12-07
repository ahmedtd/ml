package toolbox

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"

	"github.com/ahmedtd/ml/toolbox/tensor"
)

func TestSlice(t *testing.T) {
	cases := []struct {
		big         []int
		axis, start int
		n           int // length of the block along axis
	}{
		{[]int{7}, 0, 2, 3},
		{[]int{4, 9}, 1, 0, 9},          // the whole tensor
		{[]int{4, 9}, 1, 6, 3},          // a trailing block of columns
		{[]int{5, 3}, 0, 1, 2},          // rows
		{[]int{2, 6, 3, 4}, 1, 2, 3},    // a middle axis
		{[]int{3, 2, 5}, 2, 4, 1},       // one column of the last axis
		{[]int{2, 3, 4}, 0, 1, 0},       // an empty block
		{[]int{6, 9216}, 1, 3072, 3072}, // Flux's k from qkv
		{[]int{1, 3, 2, 5, 7}, 3, 1, 3}, // rank 5
	}
	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			small := slices.Clone(c.big)
			small[c.axis] = c.n
			for _, accumulate := range []bool{false, true} {
				name := fmt.Sprintf("%s/%v_axis%d_%d+%d_acc%v", accName, c.big, c.axis, c.start, c.n, accumulate)
				t.Run(name, func(t *testing.T) {
					r := rand.New(rand.NewSource(5))
					big, sm := randAF32(r, c.big...), randOrEmpty(r, small...)
					bigStrides, smallStrides := tensor.Strides(c.big), tensor.Strides(small)
					// bigIndex maps an index of the small tensor to the big one.
					bigIndex := func(si int) int {
						bi := 0
						for d := range small {
							k := si / smallStrides[d] % small[d]
							if d == c.axis {
								k += c.start
							}
							bi += k * bigStrides[d]
						}
						return bi
					}

					// Slice: big → small.
					prior := randOrEmpty(r, small...)
					want := make([]float64, len(prior.V))
					if accumulate {
						want, _ = startFrom(prior)
					}
					for si := range want {
						want[si] += float64(big.V[bigIndex(si)])
					}
					y := up(t, acc, prior)
					if err := acc.Slice(up(t, acc, big), y, c.axis, c.start, accumulate); err != nil {
						t.Fatalf("Slice: %v", err)
					}
					checkRel(t, "Slice", down(t, acc, y), want, 1e-6)

					// SliceInto: small → big, leaving the rest of big alone.
					want, _ = startFrom(big)
					for si, v := range sm.V {
						bi := bigIndex(si)
						if !accumulate {
							want[bi] = 0
						}
						want[bi] += float64(v)
					}
					y = up(t, acc, big)
					if err := acc.SliceInto(up(t, acc, sm), y, c.axis, c.start, accumulate); err != nil {
						t.Fatalf("SliceInto: %v", err)
					}
					checkRel(t, "SliceInto", down(t, acc, y), want, 1e-6)
				})
			}
		}

		t.Run(accName+"/errors", func(t *testing.T) {
			x := alloc(t, acc, 4, 6)
			wantErr(t, "axis", acc.Slice(x, alloc(t, acc, 4, 2), 2, 0, false), "out of range")
			wantErr(t, "other axis differs", acc.Slice(x, alloc(t, acc, 3, 2), 1, 0, false), "shape")
			wantErr(t, "rank", acc.Slice(x, alloc(t, acc, 4, 2, 1), 1, 0, false), "shape")
			wantErr(t, "past the end", acc.Slice(x, alloc(t, acc, 4, 2), 1, 5, false), "out of range")
			wantErr(t, "negative start", acc.SliceInto(alloc(t, acc, 4, 2), x, 1, -1, false), "out of range")
			wantErr(t, "aliased", acc.Slice(x, x, 1, 0, false), "")
		})
	}
}
