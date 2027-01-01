//go:build darwin && arm64

package mtlops

import "fmt"

// Buffers are in memory that the host and GPU share, so the host reads and
// writes them directly, when the GPU isn't using them.  Otherwise a write
// is staged, in a buffer of its own that a dispatch copies from, after the
// commands recorded before it.  Clears and those copies are dispatches of
// kernels too, so that every command is a dispatch (see stream.go).

// idle reports whether the commands recorded so far are done with b.
func (acc *Accelerator) idle(b *buffer) bool {
	return acc.stream.finished(b.lastUse)
}

// write copies data into dst at byte offset off, after every command
// recorded so far.  A write that ends partway through a word zeroes the
// rest of that word.
func (acc *Accelerator) write(dst *buffer, off uint64, data []byte) error {
	if off%4 != 0 {
		return fmt.Errorf("write at offset %d isn't word-aligned", off)
	}
	if off+uint64(len(data)) > uint64(dst.n)*4 {
		return fmt.Errorf("write of %d bytes at offset %d overflows a buffer of %d", len(data), off, dst.n*4)
	}
	if len(data) == 0 {
		return nil
	}
	size := uint64(len(data)+3) &^ 3
	if acc.idle(dst) {
		mem := dst.mb.Bytes()[off : off+size]
		copy(mem, data)
		clear(mem[len(data):])
		return nil
	}
	stage, err := acc.dev.NewBuffer(size)
	if err != nil {
		return fmt.Errorf("while staging a write: %w", err)
	}
	copy(stage.Bytes(), data)
	sb := &buffer{id: 0, mb: stage, n: int(size / 4)}
	words := int(size / 4)
	if err := acc.run(acc.fill.copy, elementwiseGrid(words), []*buffer{sb, dst}, []uint32{uint32(words), 0, uint32(off / 4)}, false); err != nil {
		stage.Release()
		return err
	}
	s := acc.stream
	s.defer_(stage.Release)
	// run may have submitted the batch.
	if s.cur != nil {
		if s.cur.staged += int(size); s.cur.staged >= maxBatchStaging {
			return s.submit()
		}
	}
	return nil
}

// clearBuffer records a clear of b.
func (acc *Accelerator) clearBuffer(b *buffer) error {
	words := int(b.mb.Len() / 4)
	return acc.run(acc.fill.fill, elementwiseGrid(words), []*buffer{b}, []uint32{uint32(words), 0}, false)
}

// copyOut copies the first len(dst) words of s into dst, waiting for queued
// operations to finish.
func (acc *Accelerator) copyOut(dst []float32, s *buffer) error {
	return acc.readBytes(f32Bytes(dst), s)
}

// readBytes copies the first len(dst) bytes of s, a multiple of 4, into
// dst, waiting for queued operations to finish.
func (acc *Accelerator) readBytes(dst []byte, s *buffer) error {
	// Download promises to wait for everything, and to report errors.
	if err := acc.sync(); err != nil {
		return err
	}
	copy(dst, s.mb.Bytes()[:len(dst)])
	return nil
}
