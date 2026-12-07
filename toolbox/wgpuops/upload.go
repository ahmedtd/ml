package wgpuops

import (
	"context"
	"fmt"

	"github.com/gogpu/wgpu"
)

// Large uploads go through a pair of persistent staging buffers rather than
// Queue.WriteBuffer, which allocates (and frees) a dedicated staging buffer
// for every large write.  Measured on an RTX 5080 with 132 MB writes, that
// gives about 7 GB/s instead of about 3: it matters for models whose
// weights are streamed to the GPU on every step.

const (
	// stageSize is the size of each staging buffer, in bytes.
	stageSize = 128 << 20

	// stagedMin is the smallest write that goes through the staging
	// buffers; smaller ones use Queue.WriteBuffer.
	stagedMin = 1 << 20
)

// write copies data into dst at byte offset off, after every command
// recorded so far.  len(data) must be even; a write that ends halfway
// through a word zeroes the rest of that word.
func (acc *Accelerator) write(dst *buffer, off uint64, data []byte) error {
	if len(data)%2 != 0 || off%4 != 0 {
		return fmt.Errorf("write of %d bytes at offset %d isn't word-aligned", len(data), off)
	}
	if len(data) < stagedMin {
		// Queue writes take effect before any commands submitted after
		// them, so submit the pending commands first: they must see dst's
		// old contents.
		if err := acc.flush(); err != nil {
			return err
		}
		if len(data)%4 != 0 {
			data = append(data[:len(data):len(data)], 0, 0)
		}
		if err := acc.queue.WriteBuffer(dst.buf, off, data); err != nil {
			return fmt.Errorf("while writing buffer: %w", err)
		}
		return nil
	}
	for len(data) > 0 {
		n := min(len(data), stageSize)
		if err := acc.writeStaged(dst, off, data[:n]); err != nil {
			return err
		}
		data = data[n:]
		off += uint64(n)
	}
	return nil
}

// writeStaged writes up to stageSize bytes through the next staging buffer.
func (acc *Accelerator) writeStaged(dst *buffer, off uint64, data []byte) error {
	if acc.stages[acc.nextStage] == nil {
		s, err := acc.device.CreateBuffer(&wgpu.BufferDescriptor{
			Label: "upload staging",
			Size:  stageSize,
			Usage: wgpu.BufferUsageMapWrite | wgpu.BufferUsageCopySrc,
		})
		if err != nil {
			return fmt.Errorf("while creating staging buffer: %w", err)
		}
		acc.stages[acc.nextStage] = s
	}
	s := acc.stages[acc.nextStage]
	acc.nextStage = (acc.nextStage + 1) % len(acc.stages)

	size := uint64(len(data)+3) &^ 3
	// Mapping waits for the GPU to finish the staging buffer's last copy,
	// which was submitted when it was recorded.
	ctx, cancel := context.WithTimeout(context.Background(), readbackTimeout)
	defer cancel()
	if err := s.Map(ctx, wgpu.MapModeWrite, 0, size); err != nil {
		return fmt.Errorf("while mapping staging buffer: %w", err)
	}
	rng, err := s.MappedRange(0, size)
	if err != nil {
		_ = s.Unmap()
		return fmt.Errorf("while getting staging buffer mapped range: %w", err)
	}
	b := rng.Bytes()
	copy(b, data)
	clear(b[len(data):size])
	if err := s.Unmap(); err != nil {
		return fmt.Errorf("while unmapping staging buffer: %w", err)
	}

	enc, err := acc.encoder()
	if err != nil {
		return err
	}
	enc.CopyBufferToBuffer(s, 0, dst.buf, off, size)
	// Submit now, so that mapping this staging buffer again can wait for the
	// copy.
	return acc.flush()
}
