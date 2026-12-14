package wgpuops

import (
	"github.com/ahmedtd/ml/toolbox/tensor"
)

// embeddingValidWGSL is a WGSL expression that is true if the token ID id
// is an integer in [0, params.V).  The comparisons are false for NaN.
const embeddingValidWGSL = `(id >= 0.0 && id < f32(params.V) && id == floor(id))`

// embeddingWGSL looks up table rows: y[k, d] = w[ids[k], d], or 0 for an
// invalid ID.  Shapes: w (V, D), ids (N), y (N, D); n = N*D.
var embeddingWGSL = elementwiseWGSL(
	[]string{"read> w: array<f32>", "read> ids: array<f32>", "read_write> y: array<f32>"},
	"    V: u32,\n    D: u32,\n    _pad0: u32,\n",
	`        let id = ids[i / params.D];
        var v = 0.0;
        if `+embeddingValidWGSL+` {
            v = w[u32(id) * params.D + i % params.D];
        }
        y[i] = v;`)

// embeddingDjdwWGSL scatter-adds token gradients into the table gradient:
// djdw[ids[k], d] += djdy[k, d].  Shapes: ids (N), djdy (N, D), djdw (V, D).
//
// Tokens with the same ID add into the same row, and WGSL has no float
// atomics, so each invocation owns a column d and walks all the tokens in
// order.  That needs no synchronization and is deterministic; adjacent
// invocations touch adjacent addresses.  The parallelism is only D, which
// is fine for model-sized embeddings (hundreds to thousands); a faster
// version would split the tokens and reduce partial tables.
const embeddingDjdwWGSL = `
struct Params {
    N: u32,
    D: u32,
    V: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<storage, read> ids: array<f32>;
@group(0) @binding(1) var<storage, read> djdy: array<f32>;
@group(0) @binding(2) var<storage, read_write> djdw: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let N = params.N;
    let D = params.D;
    let stride = nwg.x * 256u;
    for (var d = gid.x; d < D; d = d + stride) {
        for (var k = 0u; k < N; k = k + 1u) {
            let id = ids[k];
            if ` + embeddingValidWGSL + ` {
                let j = u32(id) * D + d;
                djdw[j] = djdw[j] + djdy[k * D + d];
            }
        }
    }
}
`

// Embedding looks up a row of w for each token ID.  See toolbox.Accelerator.
func (acc *Accelerator) Embedding(w, ids, y tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"ids", "y"}, ids, y)
	if err != nil {
		return err
	}
	wb, k, err := acc.weightBuffer("w", w, weightKernels{acc.embedding, acc.embeddingF16, acc.embeddingBF16, acc.embeddingF8, acc.embeddingQ})
	if err != nil {
		return err
	}
	bufs = []*buffer{wb, bufs[0], bufs[1]}
	vocabSize, dim, n, err := tensor.EmbeddingShapes("w", w, ids, "y", y)
	if err != nil {
		return err
	}
	if n*dim == 0 {
		return nil
	}
	return acc.run(k, elementwiseGrid(n*dim), bufs,
		[]uint32{uint32(n * dim), uint32(vocabSize), uint32(dim)}, false)
}

// EmbeddingBackpropDjdw adds each token's output gradient into its row of
// djdw.  See toolbox.Accelerator.
func (acc *Accelerator) EmbeddingBackpropDjdw(ids, djdy, djdw tensor.Tensor) error {
	bufs, err := acc.buffers([]string{"ids", "djdy", "djdw"}, ids, djdy, djdw)
	if err != nil {
		return err
	}
	vocabSize, dim, n, err := tensor.EmbeddingShapes("djdw", djdw, ids, "djdy", djdy)
	if err != nil {
		return err
	}
	if n*dim == 0 || vocabSize == 0 {
		return nil
	}
	return acc.run(acc.embeddingDjdw, elementwiseGrid(dim), bufs,
		[]uint32{uint32(n), uint32(dim), uint32(vocabSize)}, false)
}
