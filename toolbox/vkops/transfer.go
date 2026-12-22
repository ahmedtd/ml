package vkops

import (
	"fmt"

	"github.com/ahmedtd/ml/toolbox/vkops/vk"
)

// readbackSize is the most bytes a download copies at once, through the
// readback buffer.
const readbackSize = 64 << 20

// write copies data into dst at byte offset off, after every command
// recorded so far, through the batch's staging memory.  A write that ends
// partway through a word zeroes the rest of that word.
func (acc *Accelerator) write(dst *buffer, off uint64, data []byte) error {
	if off%4 != 0 {
		return fmt.Errorf("write at offset %d isn't word-aligned", off)
	}
	if off+uint64(len(data)) > uint64(dst.n)*4 {
		return fmt.Errorf("write of %d bytes at offset %d overflows a buffer of %d", len(data), off, dst.n*4)
	}
	s := acc.stream
	for len(data) > 0 {
		n := min(len(data), stagingChunkSize)
		size := uint64(n+3) &^ 3
		b, stage, soff, err := s.stage(size)
		if err != nil {
			return err
		}
		mem := stage.bytes()[soff : soff+size]
		copy(mem, data[:n])
		clear(mem[n:])
		s.access(b, nil, []vk.Buffer{dst.vb.buf})
		acc.dev.d.CmdCopyBuffer(b.cb, stage.buf, dst.vb.buf, []vk.BufferCopy{{
			SrcOffset: vk.DeviceSize(soff),
			DstOffset: vk.DeviceSize(off),
			Size:      vk.DeviceSize(size),
		}})
		data = data[n:]
		off += size
	}
	return nil
}

// clearBuffer records a clear of b.
func (acc *Accelerator) clearBuffer(b *buffer) error {
	s := acc.stream
	bt, err := s.batch()
	if err != nil {
		return err
	}
	s.access(bt, nil, []vk.Buffer{b.vb.buf})
	acc.dev.d.CmdFillBuffer(bt.cb, b.vb.buf, 0, vk.DeviceSize(b.vb.size), 0)
	return nil
}

// copyOut copies the first len(dst) words of s into dst, waiting for queued
// operations to finish.
func (acc *Accelerator) copyOut(dst []float32, s *buffer) error {
	return acc.readBytes(f32Bytes(dst), s)
}

// readBytes copies the first len(dst) bytes of s, a multiple of 4, into
// dst, waiting for queued operations to finish.
func (acc *Accelerator) readBytes(dst []byte, s *buffer) error {
	if acc.readback == nil {
		rb, err := acc.alloc.newVkBuffer(readbackSize, vk.BufferUsageTransferDstBit, memReadback)
		if err != nil {
			return fmt.Errorf("while creating readback buffer: %w", err)
		}
		acc.readback = rb
	}
	st := acc.stream
	for off := 0; off < len(dst); off += readbackSize {
		n := min(len(dst)-off, readbackSize)
		b, err := st.batch()
		if err != nil {
			return err
		}
		st.access(b, []vk.Buffer{s.vb.buf}, []vk.Buffer{acc.readback.buf})
		acc.dev.d.CmdCopyBuffer(b.cb, s.vb.buf, acc.readback.buf, []vk.BufferCopy{{
			SrcOffset: vk.DeviceSize(off),
			Size:      vk.DeviceSize(n),
		}})
		// Make the copy visible to the host.
		acc.dev.d.CmdMemoryBarrier(b.cb, vk.PipelineStageTransferBit, vk.PipelineStageHostBit, &vk.MemoryBarrier{
			SType:         vk.StructureTypeMemoryBarrier,
			SrcAccessMask: vk.AccessTransferWriteBit,
			DstAccessMask: vk.AccessHostReadBit,
		})
		if err := st.sync(); err != nil {
			return err
		}
		copy(dst[off:off+n], acc.readback.bytes()[:n])
	}
	return nil
}
