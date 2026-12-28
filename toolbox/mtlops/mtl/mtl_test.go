//go:build darwin && arm64

package mtl

import (
	"encoding/binary"
	"testing"
)

func TestDispatch(t *testing.T) {
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip(err)
	}
	defer d.Release()
	t.Logf("%s: max buffer %d MiB, working set %d MiB, Apple10 %v, Metal4 %v", d.Name(),
		d.MaxBufferLength()>>20, d.RecommendedMaxWorkingSetSize()>>20, d.SupportsFamily(GPUFamilyApple10), d.SupportsFamily(GPUFamilyMetal4))
	lib, err := d.NewLibrary(`
#include <metal_stdlib>
using namespace metal;
kernel void twice(device const uint* x [[buffer(0)]], device uint* y [[buffer(1)]], constant uint& add [[buffer(2)]],
		uint i [[thread_position_in_grid]]) {
	y[i] = 2 * x[i] + add;
}
`, LanguageVersion3_2, false)
	if err != nil {
		t.Fatal(err)
	}
	defer lib.Release()
	if got := lib.FunctionNames(); len(got) != 1 || got[0] != "twice" {
		t.Errorf("FunctionNames() = %q, want [twice]", got)
	}
	p, err := d.NewComputePipeline(lib, "twice")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Release()
	if _, err := d.NewComputePipeline(lib, "nope"); err == nil {
		t.Error("NewComputePipeline of a missing function succeeded")
	}
	if _, err := d.NewLibrary("this isn't MSL", LanguageVersion3_2, false); err == nil {
		t.Error("NewLibrary of bad source succeeded")
	}

	const n = 1024
	x, err := d.NewBuffer(4 * n)
	if err != nil {
		t.Fatal(err)
	}
	defer x.Release()
	y, err := d.NewBuffer(4 * n)
	if err != nil {
		t.Fatal(err)
	}
	defer y.Release()
	for i := range n {
		binary.LittleEndian.PutUint32(x.Bytes()[4*i:], uint32(i))
	}
	q, err := d.NewCommandQueue()
	if err != nil {
		t.Fatal(err)
	}
	defer q.Release()
	cb, enc, err := q.CommandBuffer()
	if err != nil {
		t.Fatal(err)
	}
	defer cb.Release()
	defer enc.Release()
	enc.SetPipeline(p)
	enc.SetBuffer(x, 0, 0)
	enc.SetBuffer(y, 0, 1)
	enc.SetBytes([]byte{7, 0, 0, 0}, 2)
	enc.Dispatch(Size{n / 64, 1, 1}, Size{64, 1, 1})
	enc.EndEncoding()
	cb.Commit()
	cb.WaitUntilCompleted()
	if s := cb.Status(); s != StatusCompleted {
		t.Fatalf("status %d: %v", s, cb.Err())
	}
	for i := range n {
		if got, want := binary.LittleEndian.Uint32(y.Bytes()[4*i:]), uint32(2*i+7); got != want {
			t.Fatalf("y[%d] = %d, want %d", i, got, want)
		}
	}
	if cb.GPUTime() <= 0 {
		t.Errorf("GPUTime() = %v", cb.GPUTime())
	}
}
