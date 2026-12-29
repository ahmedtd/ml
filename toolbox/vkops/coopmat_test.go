package vkops

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/matmul"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// TestSPIRVUpToDate checks that "go generate" was run after the last change
// to coopmat.comp.
func TestSPIRVUpToDate(t *testing.T) {
	src, err := spirvFS.ReadFile("spirv/coopmat.comp")
	if err != nil {
		t.Fatal(err)
	}
	want, err := spirvFS.ReadFile("spirv/coopmat.comp.sha256")
	if err != nil {
		t.Fatal(err)
	}
	if sum := sha256.Sum256(src); hex.EncodeToString(sum[:]) != strings.TrimSpace(string(want)) {
		t.Error("spirv/coopmat.comp has changed since it was compiled; run go generate")
	}
}

func newBF16Accelerator(t testing.TB) *Accelerator {
	t.Helper()
	acc := newTestAccelerator(t)
	if !acc.SetBF16(true) {
		t.Skip("no cooperative matrix support")
	}
	return acc
}

// toBF16 rounds v to bfloat16, to nearest even.
func toBF16(v float32) uint16 {
	u := math.Float32bits(v)
	return uint16((u + 0x7fff + u>>16&1) >> 16)
}

func randomArray(r *rand.Rand, shape ...int) *array.AF32 {
	a := array.MakeAF32(shape...)
	for i := range a.V {
		a.V[i] = float32(r.NormFloat64())
	}
	return a
}

// checkClose compares got with want, whose elements are sums with absolute
// values summing to mag: rounding both factors of each term to bfloat16
// changes it by at most 2^-7 or so.
func checkClose(t *testing.T, got []float32, want, mag []float64) {
	t.Helper()
	bad := 0
	for i := range want {
		if d := math.Abs(float64(got[i]) - want[i]); !(d <= mag[i]*0x1.1p-7+1e-6) {
			if bad++; bad <= 5 {
				t.Errorf("element %d is %v, want %v (error %.2g, magnitude %.2g)", i, got[i], want[i], d, mag[i])
			}
		}
	}
	if bad > 5 {
		t.Errorf("%d of %d elements are wrong", bad, len(want))
	}
}

// TestDenseBF16 checks the cooperative matrix dense kernels on sizes that
// are and aren't multiples of their blocks and tiles.  The output tensor is
// followed by nothing, so it also runs out-of-bounds tiles.
//
// It runs with the kernels converting w themselves, and with it converted
// first.
func TestDenseBF16(t *testing.T) {
	t.Run("fused", testDenseBF16)
	saved := denseFusedMaxRows
	defer func() { denseFusedMaxRows = saved }()
	denseFusedMaxRows = [len(denseFormats)]int{math.MaxInt}
	t.Run("converted first", testDenseBF16)
}

func testDenseBF16(t *testing.T) {
	acc := newBF16Accelerator(t)
	r := rand.New(rand.NewPCG(1, 2))
	for _, c := range [][3]int{{64, 16, 64}, {128, 48, 192}, {16, 1, 1}, {17, 15, 33}, {65, 17, 63}, {100, 100, 100}, {80, 64, 16}, {130, 31, 129}, {33, 128, 70}, {130, 256, 129}} {
		B, I, O := c[0], c[1], c[2]
		for _, dtype := range []tensor.DType{tensor.F32, tensor.F16, tensor.BF16, tensor.F8E4M3, tensor.F8B128} {
			if dtype == tensor.F8B128 && I%128 != 0 {
				continue
			}
			t.Run(fmt.Sprintf("%dx%dx%d %v", B, I, O, dtype), func(t *testing.T) {
				xa, ba, wa := randomArray(r, B, I), randomArray(r, O), randomArray(r, O, I)
				var w tensor.Tensor
				var err error
				switch dtype {
				case tensor.F32:
					w = upload(t, acc, wa)
				case tensor.F8E4M3, tensor.F8B128:
					bits := make([]uint8, O*I)
					for i := range bits {
						bits[i] = uint8(r.UintN(2)<<7 | r.UintN(0x48)) // up to 4
					}
					if dtype == tensor.F8E4M3 {
						array.F8E4M3ToF32(wa.V, bits)
						if w, err = acc.Alloc8(O, I); err == nil {
							err = acc.Upload8(w, bits)
						}
						break
					}
					// Scales for blocks of 2 rows, not powers of 2, so that
					// the products round.
					scales := make([]float32, (O+1)/2*I/128)
					for i := range scales {
						scales[i] = 0.3 + r.Float32()
					}
					packed := make([]byte, O*I/128*132)
					array.PackF8B128(packed, bits, scales, O, I, 2)
					array.DecodeF8B128(wa.V, packed)
					if w, err = acc.AllocQuant(dtype, O, I); err == nil {
						err = acc.UploadQuant(w, packed)
					}
				default:
					bits := make([]uint16, O*I)
					for i := range bits {
						if dtype == tensor.BF16 {
							bits[i] = toBF16(wa.V[i])
						} else {
							bits[i] = uint16(r.UintN(2)<<15 | r.UintN(0x4400)) // up to 4
						}
					}
					if dtype == tensor.BF16 {
						array.BF16ToF32(wa.V, bits)
					} else {
						array.F16ToF32(wa.V, bits)
					}
					if w, err = acc.Alloc16(dtype, O, I); err == nil {
						err = acc.Upload16(w, bits)
					}
				}
				if err != nil {
					t.Fatal(err)
				}
				y, err := acc.Alloc(B, O)
				if err != nil {
					t.Fatal(err)
				}
				if err := acc.Dense(w, upload(t, acc, xa), upload(t, acc, ba), y); err != nil {
					t.Fatal(err)
				}
				got := array.MakeAF32(B, O)
				if err := acc.Download(got, y); err != nil {
					t.Fatal(err)
				}
				want, mag := make([]float64, B*O), make([]float64, B*O)
				for b := range B {
					for o := range O {
						s, m := float64(ba.V[o]), 0.0
						for i := range I {
							p := float64(xa.V[b*I+i]) * float64(wa.V[o*I+i])
							s, m = s+p, m+math.Abs(p)
						}
						want[b*O+o], mag[b*O+o] = s, m
					}
				}
				checkClose(t, got.V, want, mag)
			})
		}
	}
}

// TestMatMulBF16 is TestDenseBF16 for MatMul, including the forms that stay
// in float32.
func TestMatMulBF16(t *testing.T) {
	acc := newBF16Accelerator(t)
	r := rand.New(rand.NewPCG(3, 4))
	for _, c := range [][4]int{{1, 64, 16, 64}, {3, 128, 128, 192}, {2, 17, 15, 33}, {3, 65, 17, 63}, {2, 100, 100, 100}, {2, 8, 20, 70}} {
		for _, p := range []matmul.Params{{}, {TransB: true, Scale: 0.125}, {TransA: true}, {Scale: -2, Accumulate: true},
			{TransA: true, Scale: 0.5, Accumulate: true}, {TransB: true, Accumulate: true}, {TransA: true, TransB: true, Accumulate: true}} {
			t.Run(fmt.Sprintf("%v %+v", c, p), func(t *testing.T) {
				batch, M, K, N := c[0], c[1], c[2], c[3]
				as, bs := []int{batch, M, K}, []int{batch, K, N}
				if p.TransA {
					as = []int{batch, K, M}
				}
				if p.TransB {
					bs = []int{batch, N, K}
				}
				a, b, y0 := randomArray(r, as...), randomArray(r, bs...), randomArray(r, batch, M, N)
				g, err := matmul.NewGeometry("a", as, "b", bs, "y", y0.Shape, p)
				if err != nil {
					t.Fatal(err)
				}
				y := upload(t, acc, y0)
				if err := acc.MatMul(upload(t, acc, a), upload(t, acc, b), y, p); err != nil {
					t.Fatal(err)
				}
				got := array.MakeAF32(y0.Shape...)
				if err := acc.Download(got, y); err != nil {
					t.Fatal(err)
				}
				want, mag := make([]float64, len(y0.V)), make([]float64, len(y0.V))
				scale := float64(p.EffectiveScale())
				for z := range batch {
					for i := range M {
						for j := range N {
							var s, m float64
							for k := range K {
								v := scale * float64(a.V[g.AIndex(z, i, k)]) * float64(b.V[g.BIndex(z, k, j)])
								s, m = s+v, m+math.Abs(v)
							}
							o := g.YIndex(z, i, j)
							if p.Accumulate {
								s += float64(y0.V[o])
							}
							want[o], mag[o] = s, m
						}
					}
				}
				checkClose(t, got.V, want, mag)
			})
		}
	}
}

// TestDenseBackpropBF16 checks that BackpropDjdw and BackpropDjdx, with the
// cooperative matrix kernels and without, add the right products to what's
// there, for each format of w.
func TestDenseBackpropBF16(t *testing.T) {
	acc := newBF16Accelerator(t)
	r := rand.New(rand.NewPCG(5, 6))
	for _, c := range [][3]int{{128, 64, 192}, {130, 33, 129}, {200, 100, 20}, {64, 17, 4}, {5, 40, 70}} {
		B, I, O := c[0], c[1], c[2]
		x, djdy := randomArray(r, 2, B/2, I), randomArray(r, 2, B/2, O)
		if B%2 != 0 {
			x, djdy = randomArray(r, B, I), randomArray(r, B, O)
		}
		xT, djdyT := upload(t, acc, x), upload(t, acc, djdy)
		check := func(t *testing.T, y tensor.Tensor, y0 *array.AF32, M, K, N int, term func(i, k, j int) float64) {
			t.Helper()
			got := array.MakeAF32(y0.Shape...)
			if err := acc.Download(got, y); err != nil {
				t.Fatal(err)
			}
			want, mag := make([]float64, M*N), make([]float64, M*N)
			for i := range M {
				for j := range N {
					s, m := float64(y0.V[i*N+j]), 0.0
					for k := range K {
						v := term(i, k, j)
						s, m = s+v, m+math.Abs(v)
					}
					want[i*N+j], mag[i*N+j] = s, m
				}
			}
			checkClose(t, got.V, want, mag)
		}
		t.Run(fmt.Sprintf("djdw %v", c), func(t *testing.T) {
			y0 := randomArray(r, O, I)
			y := upload(t, acc, y0)
			if err := acc.BackpropDjdw(xT, djdyT, y); err != nil {
				t.Fatal(err)
			}
			check(t, y, y0, O, B, I, func(i, k, j int) float64 { return float64(djdy.V[k*O+i]) * float64(x.V[k*I+j]) })
		})
		for _, dtype := range []tensor.DType{tensor.F32, tensor.F16, tensor.BF16, tensor.F8E4M3} {
			t.Run(fmt.Sprintf("djdx %v %v", c, dtype), func(t *testing.T) {
				wa := randomArray(r, O, I)
				w, err := upload(t, acc, wa), error(nil)
				bits := make([]uint16, O*I)
				switch dtype {
				case tensor.F16:
					for i := range bits {
						bits[i] = uint16(r.UintN(2)<<15 | r.UintN(0x4400)) // up to 4
					}
					array.F16ToF32(wa.V, bits)
				case tensor.BF16:
					for i := range bits {
						bits[i] = toBF16(wa.V[i])
					}
					array.BF16ToF32(wa.V, bits)
				case tensor.F8E4M3:
					bits8 := make([]uint8, O*I)
					for i := range bits8 {
						bits8[i] = uint8(r.UintN(2)<<7 | r.UintN(0x48)) // up to 4
					}
					array.F8E4M3ToF32(wa.V, bits8)
					if w, err = acc.Alloc8(O, I); err == nil {
						err = acc.Upload8(w, bits8)
					}
				}
				if dtype.Is16() {
					if w, err = acc.Alloc16(dtype, O, I); err == nil {
						err = acc.Upload16(w, bits)
					}
				}
				if err != nil {
					t.Fatal(err)
				}
				y0 := randomArray(r, x.Shape...)
				y := upload(t, acc, y0)
				if err := acc.BackpropDjdx(djdyT, w, y); err != nil {
					t.Fatal(err)
				}
				check(t, y, y0, B, O, I, func(i, k, j int) float64 { return float64(djdy.V[i*O+k]) * float64(wa.V[k*I+j]) })
			})
		}
	}
}

// TestSetBF16 checks that the setting takes effect, and that it's off by
// default.
func TestSetBF16(t *testing.T) {
	acc := newBF16Accelerator(t)
	one := array.MakeAF32(16, 1)
	for i := range one.V {
		one.V[i] = 1
	}
	const v = 1 + 0x1p-12 // rounds to 1 in bfloat16
	x, w, b := upload(t, acc, one), upload(t, acc, &array.AF32{V: []float32{v}, Shape: []int{1, 1}}), upload(t, acc, array.MakeAF32(1))
	y := upload(t, acc, array.MakeAF32(16, 1))
	result := func() float32 {
		t.Helper()
		if err := acc.Dense(w, x, b, y); err != nil {
			t.Fatal(err)
		}
		got := array.MakeAF32(16, 1)
		if err := acc.Download(got, y); err != nil {
			t.Fatal(err)
		}
		return got.V[15]
	}
	if got := result(); got != 1 {
		t.Errorf("with BF16 on: got %v, want 1", got)
	}
	acc.SetBF16(false)
	if got := result(); got != v {
		t.Errorf("with BF16 off: got %v, want %v", got, float32(v))
	}
	if newTestAccelerator(t).bf16 {
		t.Error("BF16 is on by default")
	}
}

func BenchmarkDense(b *testing.B) {
	for _, on := range []bool{false, true} {
		for _, dtype := range []tensor.DType{tensor.BF16, tensor.F8E4M3} {
			b.Run(fmt.Sprintf("%v bf16=%v", dtype, on), func(b *testing.B) {
				acc := newBF16Accelerator(b)
				acc.SetBF16(on)
				const T, I, O = 4352, 3072, 12288 // a Flux MLP at 1024x1024
				x, bias := upload(b, acc, array.MakeAF32(T, I)), upload(b, acc, array.MakeAF32(O))
				var w tensor.Tensor
				var err error
				if dtype == tensor.F8E4M3 {
					w, err = acc.Alloc8(O, I)
				} else {
					w, err = acc.Alloc16(dtype, O, I)
				}
				if err != nil {
					b.Fatal(err)
				}
				y := upload(b, acc, array.MakeAF32(T, O))
				benchmarkProduct(b, acc, 2*T*I*O, func() error { return acc.Dense(w, x, bias, y) })
			})
		}
	}
}

// BenchmarkDenseBackprop times the gradients of a MOSS-Image feed-forward
// layer at 1024x1024, and of a rank 32 LoRA's matrix after it.
func BenchmarkDenseBackprop(b *testing.B) {
	const T, I, O, R = 4352, 3072, 16384, 32
	for _, on := range []bool{false, true} {
		b.Run(fmt.Sprintf("djdx bf16=%v", on), func(b *testing.B) {
			acc := newBF16Accelerator(b)
			acc.SetBF16(on)
			w, err := acc.Alloc16(tensor.BF16, O, I)
			if err != nil {
				b.Fatal(err)
			}
			djdy, djdx := upload(b, acc, array.MakeAF32(T, O)), upload(b, acc, array.MakeAF32(T, I))
			benchmarkProduct(b, acc, 2*T*I*O, func() error { return acc.BackpropDjdx(djdy, w, djdx) })
		})
		for _, in := range []int{R, I} {
			b.Run(fmt.Sprintf("djdw in=%d bf16=%v", in, on), func(b *testing.B) {
				acc := newBF16Accelerator(b)
				acc.SetBF16(on)
				x, djdy, djdw := upload(b, acc, array.MakeAF32(T, in)), upload(b, acc, array.MakeAF32(T, O)), upload(b, acc, array.MakeAF32(O, in))
				benchmarkProduct(b, acc, float64(2*T*in*O), func() error { return acc.BackpropDjdw(x, djdy, djdw) })
			})
		}
	}
}

func BenchmarkMatMul(b *testing.B) {
	const H, M, T, D = 24, 512, 4352, 128 // a chunk of Flux attention
	for _, on := range []bool{false, true} {
		b.Run(fmt.Sprintf("qk bf16=%v", on), func(b *testing.B) {
			acc := newBF16Accelerator(b)
			acc.SetBF16(on)
			q, k, s := upload(b, acc, array.MakeAF32(H, M, D)), upload(b, acc, array.MakeAF32(H, T, D)), upload(b, acc, array.MakeAF32(H, M, T))
			benchmarkProduct(b, acc, 2*H*M*T*D, func() error { return acc.MatMul(q, k, s, matmul.Params{TransB: true}) })
		})
		b.Run(fmt.Sprintf("sv bf16=%v", on), func(b *testing.B) {
			acc := newBF16Accelerator(b)
			acc.SetBF16(on)
			s, v, y := upload(b, acc, array.MakeAF32(H, M, T)), upload(b, acc, array.MakeAF32(H, T, D)), upload(b, acc, array.MakeAF32(H, M, D))
			benchmarkProduct(b, acc, 2*H*M*T*D, func() error { return acc.MatMul(s, v, y, matmul.Params{}) })
		})
	}
}

// benchmarkProduct times f, which records a product of the given number of
// floating-point operations.
func benchmarkProduct(b *testing.B, acc *Accelerator, flop float64, f func() error) {
	if err := f(); err != nil {
		b.Fatal(err)
	}
	if err := acc.sync(); err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if err := f(); err != nil {
			b.Fatal(err)
		}
		// Waiting for each one costs little next to the product itself.
		if err := acc.sync(); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(flop*float64(b.N)/b.Elapsed().Seconds()/1e12, "TFLOPS")
}

// BenchmarkDenseFused times the cooperative matrix Dense, a Gemma 4 12B MLP's
// shape, with w converted to bfloat16 by the kernel ("fused") and first,
// for each of denseFormats but BF16.  It's where denseFusedMaxRows is from.
func BenchmarkDenseFused(b *testing.B) {
	const I, O = 3840, 15360
	acc := newBF16Accelerator(b)
	acc.SetBF16(true)
	saved := denseFusedMaxRows
	defer func() { denseFusedMaxRows = saved }()
	for _, dtype := range denseFormats[1:] {
		var w tensor.Tensor
		var err error
		switch dtype {
		case tensor.F16:
			w, err = acc.Alloc16(dtype, O, I)
		case tensor.F8E4M3:
			w, err = acc.Alloc8(O, I)
		default:
			w, err = acc.AllocQuant(dtype, O, I)
		}
		if err != nil {
			b.Fatal(err)
		}
		for _, T := range []int{16, 256, 512, 1024, 2048, 4096} {
			for _, fused := range []bool{true, false} {
				b.Run(fmt.Sprintf("%v/T=%d/fused=%v", dtype, T, fused), func(b *testing.B) {
					denseFusedMaxRows = [len(denseFormats)]int{math.MaxInt}
					if fused {
						denseFusedMaxRows = [len(denseFormats)]int{math.MaxInt, math.MaxInt, math.MaxInt, math.MaxInt}
					}
					x, bias, y := upload(b, acc, array.MakeAF32(T, I)), upload(b, acc, array.MakeAF32(O)), upload(b, acc, array.MakeAF32(T, O))
					benchmarkProduct(b, acc, float64(2*T*I*O), func() error { return acc.Dense(w, x, bias, y) })
				})
			}
		}
	}
}
