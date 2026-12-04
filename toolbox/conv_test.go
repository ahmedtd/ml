package toolbox

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/conv"
)

// convRef is a float64 reference for the convolution ops, written as
// directly as possible from the definitions in Accelerator.
type convRef struct {
	g conv.Geometry
}

// forEach calls f for every (output pixel, tap) pair whose input pixel is in
// bounds, with the flat indices into x (or djdx), w, and y (or djdy).
func (r convRef) forEach(f func(xi, wi, yi int)) {
	g := r.g
	for n := range g.N {
		for oh := range g.OH {
			for ow := range g.OW {
				for co := range g.Cout {
					for kh := range g.KH {
						for kw := range g.KW {
							ih := oh*g.StrideH - g.PadH + kh
							iw := ow*g.StrideW - g.PadW + kw
							if ih < 0 || iw < 0 || ih >= g.H || iw >= g.W {
								continue
							}
							for ci := range g.Cin {
								f(((n*g.H+ih)*g.W+iw)*g.Cin+ci,
									((co*g.KH+kh)*g.KW+kw)*g.Cin+ci,
									((n*g.OH+oh)*g.OW+ow)*g.Cout+co)
							}
						}
					}
				}
			}
		}
	}
}

func TestConv2DConformance(t *testing.T) {
	type tc struct {
		n, h, w, cin, kh, kw, cout int
		p                          conv.Params
	}
	cases := []tc{
		{1, 1, 1, 1, 1, 1, 1, conv.Unit},
		{2, 5, 5, 1, 3, 3, 4, conv.Unit},
		{2, 5, 5, 1, 3, 3, 4, conv.Same(3, 3)},
		{3, 7, 6, 3, 3, 2, 5, conv.Params{StrideH: 2, StrideW: 1, PadH: 1, PadW: 0}},
		{2, 9, 9, 4, 3, 3, 6, conv.Params{StrideH: 2, StrideW: 2, PadH: 1, PadW: 1}},
		{1, 8, 8, 2, 4, 4, 3, conv.Params{StrideH: 3, StrideW: 3, PadH: 2, PadW: 2}},
		{2, 6, 6, 17, 1, 1, 18, conv.Unit},
		{4, 12, 12, 16, 3, 3, 33, conv.Same(3, 3)},
		{8, 28, 28, 1, 5, 5, 16, conv.Params{StrideH: 2, StrideW: 2, PadH: 2, PadW: 2}},
		// M = 2185 output pixels: the GPU djdw splits the sum over them,
		// with a short final split.
		{5, 23, 19, 2, 3, 3, 4, conv.Same(3, 3)},
		// Over 65535*16 output (and input) pixels, so the GPU has to fold
		// its row tiles over two grid dimensions.
		{1, 1030, 1030, 1, 3, 3, 2, conv.Same(3, 3)},
	}

	for accName, acc := range testAccelerators(t) {
		for _, c := range cases {
			name := fmt.Sprintf("%s/x%dx%dx%dx%d_w%dx%dx%d_%+v", accName, c.n, c.h, c.w, c.cin, c.cout, c.kh, c.kw, c.p)
			t.Run(name, func(t *testing.T) {
				r := rand.New(rand.NewSource(1))
				x := randAF32(r, c.n, c.h, c.w, c.cin)
				w := randAF32(r, c.cout, c.kh, c.kw, c.cin)
				b := randAF32(r, c.cout)
				g, err := conv.NewGeometry("x", x.Shape, "w", w.Shape, c.p)
				if err != nil {
					t.Fatalf("NewGeometry: %v", err)
				}
				djdy := randAF32(r, g.OutputShape()...)
				ref := convRef{g}
				xT, wT, bT, djdyT := up(t, acc, x), up(t, acc, w), up(t, acc, b), up(t, acc, djdy)

				// Conv2D overwrites its output, which starts as garbage.
				yT := up(t, acc, filled(42, g.OutputShape()...))
				if err := acc.Conv2D(wT, xT, bT, yT, c.p); err != nil {
					t.Fatalf("Conv2D: %v", err)
				}
				y := down(t, acc, yT)
				want := make([]float64, len(y.V))
				absSum := make([]float64, len(y.V))
				for i := range want {
					want[i] = float64(b.V[i%g.Cout])
					absSum[i] = math.Abs(want[i])
				}
				ref.forEach(func(xi, wi, yi int) {
					p := float64(x.V[xi]) * float64(w.V[wi])
					want[yi] += p
					absSum[yi] += math.Abs(p)
				})
				checkClose(t, "Conv2D", y, want, absSum)

				// The gradient operations add into their outputs, so start
				// them from random values.
				djdw0 := randAF32(r, w.Shape...)
				djdwT := up(t, acc, djdw0)
				if err := acc.Conv2DBackpropDjdw(xT, djdyT, djdwT, c.p); err != nil {
					t.Fatalf("Conv2DBackpropDjdw: %v", err)
				}
				djdw := down(t, acc, djdwT)
				want, absSum = startFrom(djdw0)
				ref.forEach(func(xi, wi, yi int) {
					p := float64(x.V[xi]) * float64(djdy.V[yi])
					want[wi] += p
					absSum[wi] += math.Abs(p)
				})
				checkClose(t, "Conv2DBackpropDjdw", djdw, want, absSum)

				djdx0 := randAF32(r, x.Shape...)
				djdxT := up(t, acc, djdx0)
				if err := acc.Conv2DBackpropDjdx(djdyT, wT, djdxT, c.p); err != nil {
					t.Fatalf("Conv2DBackpropDjdx: %v", err)
				}
				djdx := down(t, acc, djdxT)
				want, absSum = startFrom(djdx0)
				ref.forEach(func(xi, wi, yi int) {
					p := float64(w.V[wi]) * float64(djdy.V[yi])
					want[xi] += p
					absSum[xi] += math.Abs(p)
				})
				checkClose(t, "Conv2DBackpropDjdx", djdx, want, absSum)
			})
		}
	}
}

// TestConv2D1x1MatchesDense checks that a 1x1, stride-1 convolution is a
// dense layer applied to every pixel.
func TestConv2D1x1MatchesDense(t *testing.T) {
	const n, h, w, cin, cout = 3, 5, 4, 7, 9
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			r := rand.New(rand.NewSource(1))
			x := randAF32(r, n, h, w, cin)
			wt := randAF32(r, cout, 1, 1, cin)
			b := randAF32(r, cout)

			yT, err := acc.Alloc(n, h, w, cout)
			if err != nil {
				t.Fatal(err)
			}
			if err := acc.Conv2D(up(t, acc, wt), up(t, acc, x), up(t, acc, b), yT, conv.Unit); err != nil {
				t.Fatalf("Conv2D: %v", err)
			}
			y := down(t, acc, yT)
			aT, err := acc.Alloc(n*h*w, cout)
			if err != nil {
				t.Fatal(err)
			}
			if err := acc.Dense(up(t, acc, array.AF32Reshape(wt, cout, cin)), up(t, acc, array.AF32Reshape(x, n*h*w, cin)), up(t, acc, b), aT); err != nil {
				t.Fatalf("Dense: %v", err)
			}
			a := down(t, acc, aT)
			for i := range a.V {
				if math.Abs(float64(a.V[i]-y.V[i])) > 1e-5 {
					t.Fatalf("y.V[%d] = %v, dense gives %v", i, y.V[i], a.V[i])
				}
			}
		})
	}
}

func TestConv2DShapeErrors(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		t.Run(accName, func(t *testing.T) {
			zeros := func(shape ...int) Tensor {
				tt, err := acc.Alloc(shape...)
				if err != nil {
					t.Fatal(err)
				}
				return tt
			}
			x := zeros(2, 5, 5, 3)
			w := zeros(4, 3, 3, 3)
			b := zeros(4)
			y := zeros(2, 3, 3, 4)
			if err := acc.Conv2D(w, x, b, y, conv.Unit); err != nil {
				t.Fatalf("Conv2D with valid shapes: %v", err)
			}

			for _, bad := range []struct {
				name string
				err  error
			}{
				{"channel mismatch", acc.Conv2D(zeros(4, 3, 3, 2), x, b, y, conv.Unit)},
				{"wrong output shape", acc.Conv2D(w, x, b, zeros(2, 5, 5, 4), conv.Unit)},
				{"wrong bias shape", acc.Conv2D(w, x, zeros(3), y, conv.Unit)},
				{"rank-2 input", acc.Conv2D(w, zeros(2, 75), b, y, conv.Unit)},
				{"zero stride", acc.Conv2D(w, x, b, y, conv.Params{})},
				{"negative padding", acc.Conv2D(w, x, b, y, conv.Params{StrideH: 1, StrideW: 1, PadH: -1})},
				{"kernel larger than input", acc.Conv2D(zeros(4, 7, 7, 3), x, b, y, conv.Unit)},
				{"djdw wrong djdy", acc.Conv2DBackpropDjdw(x, zeros(2, 5, 5, 4), w, conv.Unit)},
				{"djdx wrong djdy", acc.Conv2DBackpropDjdx(zeros(2, 5, 5, 4), w, x, conv.Unit)},
			} {
				if bad.err == nil {
					t.Errorf("%s: got nil error", bad.name)
				}
			}
		})
	}
}
