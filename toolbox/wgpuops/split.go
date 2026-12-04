package wgpuops

// Some outputs are small but are each a sum over many rows: a conv layer's
// weight and bias gradients sum over every output pixel of the batch.  One
// invocation (or workgroup) per output would leave most of the GPU idle, so
// these sums are split: a first kernel computes partial sums over splits of
// the rows, laid out as a (splits, n) matrix, and colSumAccumulateWGSL adds
// them up into the output.

const (
	// splitTargetWorkgroups is roughly how many workgroups a split sum's
	// first kernel aims to launch.  It only needs to be enough to fill a
	// large GPU several times over.
	splitTargetWorkgroups = 1024

	// splitMinRows is the fewest rows each split sums over, so that the
	// per-split overhead stays small, as does the partial sums buffer.
	splitMinRows = 256
)

// sumSplits chooses how to split a sum over m rows, for a kernel that
// launches tiles workgroups per split, with at most maxSplits splits.
// splitRows is a multiple of the tile size, and splits*splitRows covers m
// with every split nonempty (or a single empty split if m is 0).
func sumSplits(m, tiles, maxSplits int) (splits, splitRows int) {
	if m <= 0 {
		return 1, tileSize
	}
	splits = ceilDiv(splitTargetWorkgroups, tiles)
	splits = max(min(splits, ceilDiv(m, splitMinRows), maxSplits), 1)
	splitRows = ceilDiv(ceilDiv(m, splits), tileSize) * tileSize
	return ceilDiv(m, splitRows), splitRows
}

// runSplitSum records a split sum, adding the result into out.  k is the
// first kernel, run over grid g; its bindings must be, in order: inputs, the
// read-write (splits, out.n) partial sums buffer, and the uniform params
// buffer, which is filled from params.  The partial sums buffer is cached
// scratch, reused whenever the same operation is repeated.
func (acc *Accelerator) runSplitSum(k *kernel, g grid, inputs []*buffer, splits int, out *buffer, params ...uint32) error {
	n := out.n
	if n == 0 {
		return nil
	}
	refs := append(append([]*buffer(nil), inputs...), out)
	partial, err := acc.scratch(cacheKey(k.label, refs, params), refs, splits*n)
	if err != nil {
		return err
	}
	if err := acc.run(k, g, append(append([]*buffer(nil), inputs...), partial), params, false); err != nil {
		return err
	}
	reduceGrid := grid{uint32(min(ceilDiv(n, colSumAccumulateWorkgroupSize), colSumAccumulateMaxWorkgroups)), 1, 1}
	return acc.run(acc.colSumAccumulate, reduceGrid, []*buffer{partial, out}, []uint32{uint32(splits), uint32(n)}, false)
}
