package toolbox

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/ahmedtd/ml/toolbox/array"
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// Conformance tests for block-quantized tensors, as Test16BitWeights.

var quantTypes = []tensor.DType{tensor.Q8_0, tensor.Q4_K, tensor.Q6_K, tensor.F8B128}

// randQuant returns random blocks of dtype for a tensor of shape: random
// bytes, but for the f16 scales, which are finite.
func randQuant(r *rand.Rand, dtype tensor.DType, shape ...int) []byte {
	n, err := dtype.QuantBytes(shape)
	if err != nil {
		panic(err)
	}
	b := make([]byte, n)
	r.Read(b)
	_, size := dtype.Block()
	var halves []int // offsets of the scales in a block
	switch dtype {
	case tensor.Q8_0:
		halves = []int{0}
	case tensor.Q4_K:
		halves = []int{0, 2}
	case tensor.Q6_K:
		halves = []int{208}
	case tensor.F8B128:
		// A positive or negative scale from 2^-10 to 2^0 (f32), and any
		// F8E4M3s but NaN.
		for blk := 0; blk < n; blk += size {
			binary.LittleEndian.PutUint32(b[blk:], math.Float32bits(float32(1-2*r.Intn(2))*float32(math.Ldexp(1+r.Float64(), -1-r.Intn(10)))))
			for i := blk + 4; i < blk+size; i++ {
				if b[i]&0x7f == 0x7f {
					b[i] &^= 1
				}
			}
		}
	}
	for blk := 0; blk < n; blk += size {
		for _, h := range halves {
			// A sign, an exponent from 2^-10 to 2^0, and any mantissa.
			bits := uint16(r.Intn(2))<<15 | uint16(5+r.Intn(11))<<10 | uint16(r.Intn(1024))
			b[blk+h], b[blk+h+1] = byte(bits), byte(bits>>8)
		}
	}
	return b
}

// decodeQuant decodes blocks of dtype on the host.
func decodeQuant(dtype tensor.DType, dst []float32, src []byte) {
	switch dtype {
	case tensor.Q8_0:
		array.DecodeQ8_0(dst, src)
	case tensor.Q4_K:
		array.DecodeQ4_K(dst, src)
	case tensor.Q6_K:
		array.DecodeQ6_K(dst, src)
	case tensor.F8B128:
		array.DecodeF8B128(dst, src)
	}
}

// upQuant allocates a quantized tensor holding blocks, and returns it with
// the F32 tensor holding the same values, decoded on the host.
func upQuant(t *testing.T, acc Accelerator, dtype tensor.DType, blocks []byte, shape ...int) (q, wide Tensor) {
	t.Helper()
	q, err := acc.AllocQuant(dtype, shape...)
	if err != nil {
		t.Fatalf("AllocQuant(%v, %v): %v", dtype, shape, err)
	}
	if q.DType() != dtype {
		t.Fatalf("AllocQuant tensor has DType %v, want %v", q.DType(), dtype)
	}
	if err := acc.UploadQuant(q, blocks); err != nil {
		t.Fatalf("UploadQuant: %v", err)
	}
	w := array.MakeAF32(shape...)
	decodeQuant(dtype, w.V, blocks)
	return q, up(t, acc, w)
}

// checkNear checks that got is want, to within tol times want's largest
// magnitude.
func checkNear(t *testing.T, name string, got, want *array.AF32, tol float64) {
	t.Helper()
	var big float64
	for _, v := range want.V {
		big = max(big, math.Abs(float64(v)))
	}
	for i := range want.V {
		if d := math.Abs(float64(got.V[i] - want.V[i])); !(d <= tol*big) {
			t.Fatalf("%s.V[%d] = %v, want %v (with F32 weights)", name, i, got.V[i], want.V[i])
		}
	}
}

func TestQuantizedWeights(t *testing.T) {
	for accName, acc := range testAccelerators(t) {
		for _, dtype := range quantTypes {
			t.Run(fmt.Sprintf("%s/%v", accName, dtype), func(t *testing.T) {
				r := rand.New(rand.NewSource(1))
				block, _ := dtype.Block()

				t.Run("round trip", func(t *testing.T) {
					// Large enough to be uploaded through wgpuops's
					// staging buffers.
					for _, shape := range [][]int{{block}, {3, 2 * block}, {2, 2, block}, {4096, block}} {
						q, wide := upQuant(t, acc, dtype, randQuant(r, dtype, shape...), shape...)
						checkEqual(t, "Download", down(t, acc, q), down(t, acc, wide))
						acc.Free(q)
						acc.Free(wide)
					}
				})

				// Every element of each block, as the kernels decode it.
				t.Run("Embedding", func(t *testing.T) {
					vocab, dim := 5, 2*block
					wq, wf := upQuant(t, acc, dtype, randQuant(r, dtype, vocab, dim), vocab, dim)
					ids := up(t, acc, &array.AF32{V: []float32{0, 3, 4, 2, -1, 5, 1}, Shape: []int{7}})
					yq, yf := alloc(t, acc, 7, dim), alloc(t, acc, 7, dim)
					if err := acc.Embedding(wq, ids, yq); err != nil {
						t.Fatalf("Embedding(quantized w): %v", err)
					}
					if err := acc.Embedding(wf, ids, yf); err != nil {
						t.Fatal(err)
					}
					checkEqual(t, "Embedding(quantized w)", down(t, acc, yq), down(t, acc, yf))
				})

				t.Run("Dense", func(t *testing.T) {
					in, out := 3*block, 19
					wq, wf := upQuant(t, acc, dtype, randQuant(r, dtype, out, in), out, in)
					b := up(t, acc, randAF32(r, out))
					// The GPU's tiled kernel, its matrix-vector kernel,
					// and its tiled kernel on a copy of w in BF16 (or its
					// cooperative matrix kernels if it has them).
					for _, batch := range [][]int{{2, 5}, {1}, {3}, {2, 2}, {2, 100}} {
						x := up(t, acc, randAF32(r, append(batch, in)...))
						yq, yf := alloc(t, acc, append(batch, out)...), alloc(t, acc, append(batch, out)...)
						if err := acc.Dense(wq, x, b, yq); err != nil {
							t.Fatalf("Dense(quantized w): %v", err)
						}
						if err := acc.Dense(wf, x, b, yf); err != nil {
							t.Fatal(err)
						}
						name := fmt.Sprintf("Dense(quantized w), batch %v", batch)
						switch n := tensor.Size(batch); {
						case accName != "simd" && n <= 4:
							// The GPU's matrix-vector kernel for quantized
							// w adds in another order.
							checkNear(t, name, down(t, acc, yq), down(t, acc, yf), 1e-5)
						case accName != "simd" && n > 16 && dtype == tensor.F8B128:
							// With more than a tile of rows, the GPU
							// decodes w to float32 first, exactly, so
							// only the order of the sums differs.
							checkNear(t, name, down(t, acc, yq), down(t, acc, yf), 1e-6)
						case accName != "simd" && n > 16:
							// With more than a tile of rows, the GPU
							// rounds w to bfloat16.
							checkNear(t, name, down(t, acc, yq), down(t, acc, yf), 1e-2)
						default:
							checkEqual(t, name, down(t, acc, yq), down(t, acc, yf))
						}
					}
				})

				t.Run("BackpropDjdx", func(t *testing.T) {
					in, out := block, 19
					wq, wf := upQuant(t, acc, dtype, randQuant(r, dtype, out, in), out, in)
					djdy, prior := up(t, acc, randAF32(r, 7, out)), randAF32(r, 7, in)
					dq, df := up(t, acc, prior), up(t, acc, prior)
					if err := acc.BackpropDjdx(djdy, wq, dq); err != nil {
						t.Fatalf("BackpropDjdx(quantized w): %v", err)
					}
					if err := acc.BackpropDjdx(djdy, wf, df); err != nil {
						t.Fatal(err)
					}
					checkEqual(t, "BackpropDjdx(quantized w)", down(t, acc, dq), down(t, acc, df))
				})

				t.Run("rejected", func(t *testing.T) {
					q, f32 := upQuant(t, acc, dtype, randQuant(r, dtype, 2, block), 2, block)
					_, err := acc.AllocQuant(dtype, 2, block+1)
					wantErr(t, "AllocQuant of partial blocks", err, "can't be stored")
					_, err = acc.AllocQuant(tensor.BF16, 2, block)
					wantErr(t, "AllocQuant(BF16)", err, "isn't a block-quantized format")
					wantErr(t, "Add(quantized, F32)", acc.Add(q, f32, alloc(t, acc, 2, block)), "must be F32")
					wantErr(t, "Upload into quantized", acc.Upload(q, randAF32(r, 2, block)), "must be F32")
					wantErr(t, "Upload8 into quantized", acc.Upload8(q, make([]uint8, 2*block)), "8-bit")
					wantErr(t, "UploadQuant into F32", acc.UploadQuant(f32, randQuant(r, dtype, 2, block)), "block-quantized")
					wantErr(t, "UploadQuant wrong size", acc.UploadQuant(q, randQuant(r, dtype, 1, block)), "bytes")
					_, err = acc.Reshape(q, 4, block/2)
					wantErr(t, "Reshape to partial blocks", err, "can't be stored")
				})

				t.Run("Reshape", func(t *testing.T) {
					q, wide := upQuant(t, acc, dtype, randQuant(r, dtype, 2, 2*block), 2, 2*block)
					q, err := acc.Reshape(q, 4, block)
					if err != nil {
						t.Fatal(err)
					}
					want := down(t, acc, wide)
					want.Shape = []int{4, block}
					checkEqual(t, "reshaped", down(t, acc, q), want)
				})
			})
		}
	}
}
