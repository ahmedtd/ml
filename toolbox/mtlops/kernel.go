//go:build darwin && arm64

package mtlops

import (
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/ahmedtd/ml/toolbox/mtlops/mtl"
)

// kernel is a compute pipeline and how to bind and dispatch it.
type kernel struct {
	label string
	// buffers is how it uses its buffers: see library.kernels.
	buffers  string
	pipeline mtl.Pipeline
	// threads is the threadgroup size.
	threads mtl.Size
}

// parallel calls f(i) for i from 0 to n - 1, on up to GOMAXPROCS goroutines.
func parallel(n int, f func(i int)) {
	next := make(chan int, n)
	for i := range n {
		next <- i
	}
	close(next)
	var wg sync.WaitGroup
	for range min(runtime.GOMAXPROCS(0), n) {
		wg.Go(func() {
			for i := range next {
				f(i)
			}
		})
	}
	wg.Wait()
}

// newKernels compiles libs' kernels, in parallel.  It returns those it
// created, by label, even if there's an error.
func newKernels(dev mtl.Device, libs []library) (map[string]*kernel, error) {
	compiled := make([]mtl.Library, len(libs))
	errs := make([]error, len(libs))
	parallel(len(libs), func(i int) {
		src, err := libs[i].source()
		if err != nil {
			errs[i] = err
			return
		}
		version := libs[i].langVersion
		if version == 0 {
			version = defaultLangVersion
		}
		if compiled[i], err = dev.NewLibrary(src, version, false); err != nil {
			errs[i] = fmt.Errorf("while compiling %v: %w", libs[i].files, err)
		}
	})
	defer func() {
		for i, lib := range compiled {
			if errs[i] == nil {
				lib.Release()
			}
		}
	}()
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}

	type job struct {
		lib   int
		label string
	}
	var jobs []job
	for i, l := range libs {
		for label := range l.kernels {
			jobs = append(jobs, job{i, label})
		}
	}
	ks := make([]*kernel, len(jobs))
	kerrs := make([]error, len(jobs))
	parallel(len(jobs), func(i int) {
		j := jobs[i]
		ks[i], kerrs[i] = newKernel(dev, compiled[j.lib], &libs[j.lib], j.label)
	})
	out := map[string]*kernel{}
	for _, k := range ks {
		if k != nil {
			out[k.label] = k
		}
	}
	return out, errors.Join(kerrs...)
}

func newKernel(dev mtl.Device, lib mtl.Library, l *library, label string) (*kernel, error) {
	p, err := dev.NewComputePipeline(lib, label)
	if err != nil {
		return nil, fmt.Errorf("while creating %s pipeline: %w", label, err)
	}
	threads, ok := l.threadsOf[label]
	if !ok {
		threads = l.threads
	}
	n := threads.Width * threads.Height * threads.Depth
	if most := p.MaxTotalThreadsPerThreadgroup(); n > most {
		p.Release()
		return nil, fmt.Errorf("%s has threadgroups of %d threads, but its pipeline allows %d", label, n, most)
	}
	if w := p.ThreadExecutionWidth(); w != simdWidth {
		p.Release()
		return nil, fmt.Errorf("%s has SIMD-groups of %d threads, but the kernels are written for %d", label, w, simdWidth)
	}
	return &kernel{label: label, buffers: l.kernels[label], pipeline: p, threads: threads}, nil
}

// simdWidth is the size of a SIMD-group, on every Apple GPU so far.
const simdWidth = 32

func (k *kernel) release() {
	k.pipeline.Release()
	*k = kernel{label: k.label}
}

// checkAliasing verifies that no buffer in bufs that k writes is also bound
// elsewhere.  (The kernels assume so, and the Accelerator interface forbids
// it.)
func (k *kernel) checkAliasing(bufs []*buffer) error {
	for i, b := range bufs {
		if k.buffers[i] != 'w' {
			continue
		}
		for j, other := range bufs {
			if j != i && other.id == b.id {
				return fmt.Errorf("%s: output tensor (binding %d) must not also be an input (binding %d)", k.label, i, j)
			}
		}
	}
	return nil
}
