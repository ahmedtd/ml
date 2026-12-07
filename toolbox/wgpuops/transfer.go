package wgpuops

import "github.com/gogpu/wgpu"

// NVIDIA's Vulkan driver (595.99, at least) can give a copy stale data if
// its source was written by a copy or clear in the same submission, and
// another buffer was written twice by copies or clears in between.  The
// barriers that wgpu records are correct, but the driver seems to lose track
// of the write.  So commands that copy from a tensor don't share a
// submission with earlier copies and clears.  Reads by kernels aren't
// affected.  TestTransferOrdering covers this.

// clearBuffer records a clear of b.
func (acc *Accelerator) clearBuffer(b *wgpu.Buffer) error {
	enc, err := acc.encoder()
	if err != nil {
		return err
	}
	enc.ClearBuffer(b, 0, b.Size())
	acc.transfers = true
	return nil
}

// copyBuffer records a copy of the first size bytes of src, which holds a
// tensor, to dst.
func (acc *Accelerator) copyBuffer(dst, src *wgpu.Buffer, size uint64) error {
	if acc.transfers {
		if err := acc.flush(); err != nil {
			return err
		}
	}
	enc, err := acc.encoder()
	if err != nil {
		return err
	}
	enc.CopyBufferToBuffer(src, 0, dst, 0, size)
	acc.transfers = true
	return nil
}
