//go:build darwin && arm64

package mtlops

import (
	"errors"
	"fmt"
	"runtime"
	"sync"

	"github.com/ahmedtd/ml/toolbox/mtlops/mtl"
	"github.com/ahmedtd/ml/toolbox/wgpuops"
	"github.com/gogpu/naga"
	"github.com/gogpu/naga/backend"
	"github.com/gogpu/naga/ir"
	"github.com/gogpu/naga/msl"
	"github.com/gogpu/naga/valid"
	"github.com/gogpu/naga/wgsl"
)

// mslVersion is the version naga writes the WGSL kernels' MSL for, and
// mslCompileVersion the one Metal compiles them at.
var (
	mslVersion        = msl.Version{Major: 3, Minor: 0}
	mslCompileVersion = uint64(mtl.LanguageVersion3_2)
)

// kernel is a compute pipeline and how to bind and dispatch it.
type kernel struct {
	label    string
	bindings []wgpuops.Binding
	pipeline mtl.Pipeline
	// threads is the threadgroup size.
	threads mtl.Size
	// sizes lists, for each word of naga's buffer sizes argument, the
	// binding whose size in bytes it holds; nil if the kernel has none.
	// The argument is bound after the last binding.
	sizes []int
}

// source is a kernel's source: WGSL from wgpuops.Kernels, or MSL written
// for Metal (see tensorops.go).
type source struct {
	wgpuops.Kernel
	// MSL is the kernel's MSL, with its bindings at buffer indices 0, 1, ...
	// and entry point Entry, threadgroups of Threads threads.
	MSL     string
	Entry   string
	Threads mtl.Size
	// LangVersion is the version to compile MSL at; 0 for the default.
	LangVersion uint64
}

// compiled is a source translated to MSL, ready for Metal.
type compiled struct {
	msl, entry string
	threads    mtl.Size
	sizes      []int
	version    uint64
}

// translate translates src to MSL, if it's WGSL.
func translate(src source) (compiled, error) {
	if src.WGSL == "" {
		v := src.LangVersion
		if v == 0 {
			v = mslCompileVersion
		}
		return compiled{msl: src.MSL, entry: src.Entry, threads: src.Threads, version: v}, nil
	}
	module, _, err := wgsl.Parse(src.WGSL, wgsl.ParseOptions{})
	if err != nil {
		return compiled{}, fmt.Errorf("while parsing %s: %w", src.Label, err)
	}
	info, err := valid.Validate(module, valid.Options{})
	if err != nil {
		return compiled{}, fmt.Errorf("while validating %s: %w", src.Label, err)
	}
	if module, _, err = naga.ProcessOverrides(module, info, naga.OverrideOptions{}); err != nil {
		return compiled{}, fmt.Errorf("while specializing %s: %w", src.Label, err)
	}
	if len(module.EntryPoints) != 1 {
		return compiled{}, fmt.Errorf("%s has %d entry points, want 1", src.Label, len(module.EntryPoints))
	}
	ep := module.EntryPoints[0]

	// Binding i (all in group 0) is buffer i, and the sizes argument
	// follows them.
	res := msl.EntryPointResources{Resources: map[ir.ResourceBinding]msl.BindTarget{}}
	for i, b := range src.Bindings {
		slot := uint8(i)
		res.Resources[ir.ResourceBinding{Group: 0, Binding: uint32(i)}] = msl.BindTarget{Buffer: &slot, Mutable: b == wgpuops.ReadWrite}
	}
	sizesSlot := uint8(len(src.Bindings))
	res.SizesBuffer = &sizesSlot

	var sizes []int
	for i, g := range module.GlobalVariables {
		if !needsArrayLength(module, g.Type) {
			continue
		}
		if g.Binding == nil || g.Binding.Group != 0 || int(g.Binding.Binding) >= len(src.Bindings) {
			return compiled{}, fmt.Errorf("%s: global %d has a runtime-sized array but no binding of ours", src.Label, i)
		}
		sizes = append(sizes, int(g.Binding.Binding))
	}

	code, tinfo, err := msl.Compile(module, msl.Options{
		LangVersion:      mslVersion,
		PerEntryPointMap: map[string]msl.EntryPointResources{ep.Name: res},
		BoundsCheckPolicies: backend.BoundsCheckPolicies{
			Index:  backend.BoundsCheckRestrict,
			Buffer: backend.BoundsCheckRestrict,
		},
		ZeroInitializeWorkgroupMemory: backend.ZeroInitWorkgroupPolyfill,
	})
	if err != nil {
		return compiled{}, fmt.Errorf("while translating %s to MSL: %w", src.Label, err)
	}
	if !tinfo.RequiresSizesBuffer {
		sizes = nil
	}
	entry, ok := tinfo.EntryPointNames[ep.Name]
	if !ok {
		entry = ep.Name
	}
	w := ep.Workgroup
	return compiled{
		msl:     code,
		entry:   entry,
		threads: mtl.Size{Width: uint64(max(w[0], 1)), Height: uint64(max(w[1], 1)), Depth: uint64(max(w[2], 1))},
		sizes:   sizes,
		version: mslCompileVersion,
	}, nil
}

// needsArrayLength reports whether type h is a runtime-sized array, or a
// struct whose last member is one: whether naga's MSL gives a global of it a
// field in the sizes argument.
func needsArrayLength(m *ir.Module, h ir.TypeHandle) bool {
	if int(h) >= len(m.Types) {
		return false
	}
	switch t := m.Types[h].Inner.(type) {
	case ir.ArrayType:
		return t.Size.IsRuntimeSized()
	case ir.StructType:
		if len(t.Members) == 0 {
			return false
		}
		return needsArrayLength(m, t.Members[len(t.Members)-1].Type)
	}
	return false
}

// newKernels translates and compiles srcs, in parallel.  It returns the
// kernels it created, by index in srcs, with nil for those it didn't, even
// if there's an error.
func newKernels(dev mtl.Device, srcs []source) ([]*kernel, error) {
	ks := make([]*kernel, len(srcs))
	errs := make([]error, len(srcs))
	next := make(chan int, len(srcs))
	for i := range srcs {
		next <- i
	}
	close(next)
	var wg sync.WaitGroup
	for range min(runtime.GOMAXPROCS(0), len(srcs)) {
		wg.Go(func() {
			for i := range next {
				ks[i], errs[i] = newKernel(dev, srcs[i])
			}
		})
	}
	wg.Wait()
	return ks, errors.Join(errs...)
}

func newKernel(dev mtl.Device, src source) (*kernel, error) {
	c, err := translate(src)
	if err != nil {
		return nil, err
	}
	lib, err := dev.NewLibrary(c.msl, c.version, false)
	if err != nil {
		return nil, fmt.Errorf("while compiling %s: %w", src.Label, err)
	}
	defer lib.Release()
	p, err := dev.NewComputePipeline(lib, c.entry)
	if err != nil {
		return nil, fmt.Errorf("while creating %s pipeline: %w", src.Label, err)
	}
	threads := c.threads.Width * c.threads.Height * c.threads.Depth
	if max := p.MaxTotalThreadsPerThreadgroup(); threads > max {
		p.Release()
		return nil, fmt.Errorf("%s has threadgroups of %d threads, but its pipeline allows %d", src.Label, threads, max)
	}
	return &kernel{label: src.Label, bindings: src.Bindings, pipeline: p, threads: c.threads, sizes: c.sizes}, nil
}

func (k *kernel) release() {
	k.pipeline.Release()
	*k = kernel{label: k.label}
}

// checkAliasing verifies that no buffer bound read-write in bufs is also
// bound elsewhere.  (The WGSL kernels assume so, and the Accelerator
// interface forbids it.)
func (k *kernel) checkAliasing(bufs []*buffer) error {
	for i, b := range bufs {
		if k.bindings[i] != wgpuops.ReadWrite {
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
