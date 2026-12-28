//go:build darwin && arm64

package mtlops

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestTransferOrdering runs random sequences of uploads, clears, copies and
// kernels on a few tensors, and checks that each tensor ends up with the
// right value: the barriers must order every command after those it
// depends on.  (wgpuops has the same test, for a driver bug wgpu ran into.)
func TestTransferOrdering(t *testing.T) {
	acc := newTestAccelerator(t)
	const n = 1 << 18
	r := rand.New(rand.NewPCG(5, 6))
	var ts [4]tensor.Tensor
	for i := range ts {
		ts[i] = upload(t, acc, array.MakeAF32(n))
	}
	src, got := array.MakeAF32(n), array.MakeAF32(n)
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	for range 300 {
		var want [4]float32
		var ops []string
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

// TestFreeInFlight frees tensors that queued work still uses, and allocates
// others in their place, which mustn't disturb that work: Free releases
// memory only once the GPU is done with it.
func TestFreeInFlight(t *testing.T) {
	acc := newTestAccelerator(t)
	r := rand.New(rand.NewPCG(7, 8))
	const n = 1 << 16
	a := array.MakeAF32(n)
	for i := range a.V {
		a.V[i] = r.Float32()
	}
	out := make([]tensor.Tensor, 0, 50)
	for range 50 {
		x := upload(t, acc, a)
		y, err := acc.Alloc(n)
		if err != nil {
			t.Fatal(err)
		}
		if err := acc.ReLU(x, y); err != nil {
			t.Fatal(err)
		}
		acc.Free(x)
		// Likely in x's memory.
		z := upload(t, acc, array.MakeAF32(n))
		acc.Free(z)
		out = append(out, y)
	}
	for i, y := range out {
		if got := download(t, acc, y); !slices.Equal(got.V, a.V) {
			t.Fatalf("output %d is wrong", i)
		}
	}
}

// TestManyTensors allocates more tensors than NVIDIA's driver allows
// allocations (4096), which suballocation must allow for.
func TestManyTensors(t *testing.T) {
	acc := newTestAccelerator(t)
	var ts []tensor.Tensor
	for i := range 6000 {
		x, err := acc.Alloc(16)
		if err != nil {
			t.Fatalf("Alloc %d: %v", i, err)
		}
		ts = append(ts, x)
	}
	for _, x := range ts {
		acc.Free(x)
	}
}

// TestStagedWrites uploads to a tensor that queued work still reads, which
// stages the upload, over enough dispatches that some staged copies end a
// batch.
func TestStagedWrites(t *testing.T) {
	acc := newTestAccelerator(t)
	const n = 1000
	src := upload(t, acc, array.MakeAF32(n))
	var dsts []tensor.Tensor
	for i := range 3 * maxPendingDispatches {
		dst := upload(t, acc, array.MakeAF32(n))
		if err := acc.Copy(dst, src); err != nil {
			t.Fatal(err)
		}
		dsts = append(dsts, dst)
		v := array.MakeAF32(n)
		for j := range v.V {
			v.V[j] = float32(i + 1)
		}
		if err := acc.Upload(src, v); err != nil {
			t.Fatal(err)
		}
	}
	for i, dst := range dsts {
		if got := download(t, acc, dst).V; got[0] != float32(i) || got[n-1] != float32(i) {
			t.Fatalf("copy %d got %v...%v, want %d", i, got[0], got[n-1], i)
		}
	}
}
