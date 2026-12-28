//go:build darwin && arm64

package mtlops

import (
	"github.com/ahmedtd/ml/toolbox/mtlops/mtl"
)

// Commands are recorded into a batch: a command buffer with one compute
// encoder, submitted when the host needs results, or when it holds enough
// work to keep the GPU busy.  The queue runs batches in order.
//
// Every command is a dispatch, even clears and copies (see transfer.go), so
// that a batch never switches encoders.  The encoder is serial, and buffers
// track hazards, so each dispatch sees the writes of those before it.
//
// Command buffers don't retain the buffers their commands use: a buffer
// that's freed while a batch may still use it is released once the batch
// has finished (see defer_).

const (
	// maxPendingDispatches is how many dispatches a batch records before
	// it's submitted.
	maxPendingDispatches = 64

	// maxBatchStaging is how many bytes of uploads a batch stages before
	// it's submitted.
	maxBatchStaging = 256 << 20
)

// batch is a command buffer being recorded or executed, and what it uses.
type batch struct {
	cb  mtl.CommandBuffer
	enc mtl.Encoder
	// seq numbers batches from 1, in order of creation.
	seq uint64
	// dispatches counts the dispatches recorded.
	dispatches int
	// staged counts the bytes of uploads staged.
	staged int
	// pipeline is the pipeline last set.
	pipeline *kernel
	// garbage is run once the batch has finished.
	garbage []func()
}

// stream records batches and tracks those in flight.
type stream struct {
	queue mtl.Queue
	// cur is the batch being recorded, or nil.
	cur *batch
	// inFlight are the submitted batches that may not have finished, oldest
	// first.
	inFlight []*batch
	// seq is the last batch's seq, and done the seq of the last batch known
	// to have finished.
	seq, done uint64
	// err is the first error of a batch, reported by the next sync.
	err error
}

func newStream(dev mtl.Device) (*stream, error) {
	q, err := dev.NewCommandQueue()
	if err != nil {
		return nil, err
	}
	return &stream{queue: q}, nil
}

// batch returns the batch being recorded, starting one if need be.
func (s *stream) batch() (*batch, error) {
	if s.cur != nil {
		return s.cur, nil
	}
	s.reap()
	cb, enc, err := s.queue.CommandBuffer()
	if err != nil {
		return nil, err
	}
	s.seq++
	s.cur = &batch{cb: cb, enc: enc, seq: s.seq}
	return s.cur, nil
}

// pendingSeq is the seq that work recorded now will finish with: the
// current batch's, or the next one's.
func (s *stream) pendingSeq() uint64 {
	if s.cur != nil {
		return s.cur.seq
	}
	return s.seq + 1
}

// submit submits the batch being recorded, if any.
func (s *stream) submit() error {
	b := s.cur
	if b == nil {
		return nil
	}
	s.cur = nil
	b.enc.EndEncoding()
	b.enc.Release()
	b.cb.Commit()
	s.inFlight = append(s.inFlight, b)
	return nil
}

// reap retires the batches in flight that have finished.
func (s *stream) reap() {
	n := 0
	for _, b := range s.inFlight {
		st := b.cb.Status()
		if st != mtl.StatusCompleted && st != mtl.StatusError {
			break
		}
		s.retire(b)
		n++
	}
	s.inFlight = s.inFlight[n:]
}

// retire releases a finished batch and runs its garbage.
func (s *stream) retire(b *batch) {
	if b.cb.Status() == mtl.StatusError && s.err == nil {
		s.err = b.cb.Err()
	}
	for _, f := range b.garbage {
		f()
	}
	b.cb.Release()
	s.done = b.seq
}

// sync submits the batch being recorded and waits for every batch to
// finish.  It returns the first error of any batch since the last sync.
func (s *stream) sync() error {
	if err := s.submit(); err != nil {
		return err
	}
	for _, b := range s.inFlight {
		b.cb.WaitUntilCompleted()
		s.retire(b)
	}
	s.inFlight = s.inFlight[:0]
	err := s.err
	s.err = nil
	return err
}

// finished reports whether the work recorded up to batch seq has finished.
func (s *stream) finished(seq uint64) bool {
	if seq <= s.done {
		return true
	}
	if s.cur != nil && seq >= s.cur.seq {
		return false
	}
	s.reap()
	return seq <= s.done
}

// defer_ runs f once the commands recorded so far have finished.
func (s *stream) defer_(f func()) {
	switch {
	case s.cur != nil:
		s.cur.garbage = append(s.cur.garbage, f)
	case len(s.inFlight) > 0:
		last := s.inFlight[len(s.inFlight)-1]
		last.garbage = append(last.garbage, f)
	default:
		f()
	}
}

// close waits for every batch to finish, and releases the queue.
func (s *stream) close() {
	_ = s.sync()
	s.queue.Release()
}
