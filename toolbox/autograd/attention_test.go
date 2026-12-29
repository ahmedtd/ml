package autograd

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/vkops"
)

func newVulkan(t testing.TB) *vkops.Accelerator {
	t.Helper()
	acc, err := vkops.NewAccelerator(nil)
	if err != nil {
		t.Skip(err)
	}
	t.Cleanup(acc.Close)
	return acc
}

// TestFusedAttentionGradientBF16 checks that rounding to bfloat16 changes
// FusedAttention's gradients only a little.
func TestFusedAttentionGradientBF16(t *testing.T) {
	acc := newVulkan(t)
	if !acc.SetBF16(true) {
		t.Skip("no cooperative matrix support")
	}
	const H, T, Dh = 2, 300, 64
	r := rand.New(rand.NewSource(7))
	q, k, v := randParam(r, H, T, Dh), randParam(r, H, T, Dh), randParam(r, H, T, Dh)
	out := FusedAttention(q, k, v, 0.5)
	roots := []*Value{out}
	defer Free(roots)
	djdy := randParam(r, out.Shape...).Init.V
	grads := func(bf16 bool) [][]float32 {
		acc.SetBF16(bf16)
		if err := ForwardEvaluate(acc, roots); err != nil {
			t.Fatal(err)
		}
		setGrad(t, acc, out, djdy)
		if err := Backpropagate(acc, roots); err != nil {
			t.Fatal(err)
		}
		return [][]float32{grad(t, q).V, grad(t, k).V, grad(t, v).V}
	}
	want, got := grads(false), grads(true)
	for i, name := range []string{"q", "k", "v"} {
		var diff, norm float64
		for j, w := range want[i] {
			d := float64(got[i][j] - w)
			diff += d * d
			norm += float64(w) * float64(w)
		}
		rel := math.Sqrt(diff / norm)
		t.Logf("%s: relative error %.2g", name, rel)
		if !(rel < 0.02) || diff == 0 {
			t.Errorf("%s: relative error %g, want a little, and less than 0.02", name, rel)
		}
	}
}

// BenchmarkFusedAttentionGradient times the backward pass of MOSS-Image's
// attention, for images of 512x512 and 1024x1024.
func BenchmarkFusedAttentionGradient(b *testing.B) {
	const H, Dh = 24, 128
	for _, T := range []int{1280, 4352} {
		for _, bf16 := range []bool{false, true} {
			b.Run(fmt.Sprintf("T=%d/bf16=%v", T, bf16), func(b *testing.B) {
				acc := newVulkan(b)
				if !acc.SetBF16(bf16) && bf16 {
					b.Skip("no cooperative matrix support")
				}
				q, k, v := Zeros(1, H, T, Dh), Zeros(1, H, T, Dh), Zeros(1, H, T, Dh)
				q.Trainable, k.Trainable, v.Trainable = true, true, true
				out := FusedAttention(q, k, v, 0.1)
				roots := []*Value{out}
				defer Free(roots)
				if err := ForwardEvaluate(acc, roots); err != nil {
					b.Fatal(err)
				}
				one, err := acc.Alloc(1)
				if err != nil {
					b.Fatal(err)
				}
				for b.Loop() {
					if err := Backpropagate(acc, roots); err != nil {
						b.Fatal(err)
					}
					// Any download waits for everything before it.
					if err := acc.Download(array.MakeAF32(1), one); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
