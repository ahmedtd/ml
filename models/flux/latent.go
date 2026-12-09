package flux

import (
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/array"
)

// TimestepDim is the width of the sinusoidal embeddings of the timestep and
// guidance values.
const TimestepDim = 256

// TimestepEmbedding is ComfyUI's timestep_embedding(t, 256) for one value,
// computed in float32 as it is there: [cos(1000 t f_i), sin(1000 t f_i)]
// with frequencies f_i = exp(-ln(10000) i / 128).
func TimestepEmbedding(t float32) []float32 {
	const half = TimestepDim / 2
	out := make([]float32, TimestepDim)
	t *= 1000
	logPeriod := float32(-math.Log(10000))
	for i := range half {
		freq := float32(math.Exp(float64(logPeriod * float32(i) / half)))
		arg := float64(t * freq)
		out[i] = float32(math.Cos(arg))
		out[half+i] = float32(math.Sin(arg))
	}
	return out
}

// ropeTables returns the cos and sin tables, (tt + h*w, headDim/2), for the
// rotary embeddings of tt text tokens followed by an h x w grid of image
// tokens: text tokens are at position 0 on every axis, and image token (r, c)
// is at (0, r, c).
func ropeTables(c DiTConfig, tt, h, w int) (cos, sin *array.AF32) {
	pos := make([][3]float64, tt+h*w)
	for i := range h * w {
		pos[tt+i] = [3]float64{0, float64(i / w), float64(i % w)}
	}
	return RopeTables(c.AxesDim, c.Theta, pos)
}

// RopeTables returns the cos and sin tables, (len(pos), sum(axesDim)/2), for
// the rotary embeddings of tokens with the given positions along each of 3
// axes, as ComfyUI's EmbedND computes them. Axis a contributes axesDim[a]/2
// rotation angles pos[a] * theta^(-2j/axesDim[a]), computed in float64.
func RopeTables(axesDim [3]int, theta float64, pos [][3]float64) (cos, sin *array.AF32) {
	var omegas []float64
	var axes []int
	for a, dim := range axesDim {
		for k := range dim / 2 {
			// torch.linspace(0, (dim-2)/dim, dim/2): 2k/dim.
			omegas = append(omegas, 1/math.Pow(theta, float64(2*k)/float64(dim)))
			axes = append(axes, a)
		}
	}
	half := len(omegas)
	cos, sin = array.MakeAF32(len(pos), half), array.MakeAF32(len(pos), half)
	for t, p := range pos {
		for j, omega := range omegas {
			angle := p[axes[j]] * omega
			cos.V[t*half+j], sin.V[t*half+j] = float32(math.Cos(angle)), float32(math.Sin(angle))
		}
	}
	return cos, sin
}

// Pack turns a latent (C, H, W) into tokens of p x p patches, (H/p * W/p,
// C*p*p), as ComfyUI's Flux.process_img does:
//
//	c (h ph) (w pw) -> (h w) (c ph pw)
//
// H and W must be multiples of p.
func Pack(latent *array.AF32, p int) (*array.AF32, error) {
	if len(latent.Shape) != 3 || latent.Shape[1]%p != 0 || latent.Shape[2]%p != 0 {
		return nil, fmt.Errorf("latent has shape %v, want (C, H, W) with H and W multiples of %d", latent.Shape, p)
	}
	C, H, W := latent.Shape[0], latent.Shape[1], latent.Shape[2]
	h, w := H/p, W/p
	out := array.MakeAF32(h*w, C*p*p)
	for c := range C {
		for y := range H {
			for x := range W {
				tok := (y/p)*w + x/p
				f := (c*p+y%p)*p + x%p
				out.V[tok*C*p*p+f] = latent.V[(c*H+y)*W+x]
			}
		}
	}
	return out, nil
}

// Unpack is the inverse of Pack: tokens (h*w, C*p*p) back to a latent (C,
// h*p, w*p).
func Unpack(tokens *array.AF32, h, w, p int) (*array.AF32, error) {
	if len(tokens.Shape) != 2 || tokens.Shape[0] != h*w || tokens.Shape[1]%(p*p) != 0 {
		return nil, fmt.Errorf("tokens have shape %v, want (%d, C*%d)", tokens.Shape, h*w, p*p)
	}
	C, H, W := tokens.Shape[1]/(p*p), h*p, w*p
	out := array.MakeAF32(C, H, W)
	for c := range C {
		for y := range H {
			for x := range W {
				tok := (y/p)*w + x/p
				f := (c*p+y%p)*p + x%p
				out.V[(c*H+y)*W+x] = tokens.V[tok*C*p*p+f]
			}
		}
	}
	return out, nil
}
