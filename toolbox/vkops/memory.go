package vkops

import (
	"errors"
	"fmt"
	"slices"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/vkops/vk"
)

// Device memory is allocated in blocks, which buffers are suballocated from,
// since a device allows only so many allocations (4096 on NVIDIA's driver),
// and a model can have many more tensors than that.  Buffers too large to
// share a block get an allocation of their own.

const (
	// memBlockSize is the size of each block, in bytes, and dedicatedMin
	// the size of the smallest buffer that gets an allocation of its own.
	// Each allocation seems to cost the driver more than its size (about
	// 1 MiB more, on NVIDIA's), so the fewer the better; but up to two
	// blocks of a pool can be unused (see free).  On an RTX 5080, these hold Gemma 4 12B in 450 MiB
	// less than 64 MiB blocks with dedicated allocations from 8 MiB do, and
	// 180 MiB less than wgpu.
	memBlockSize = 128 << 20
	dedicatedMin = 64 << 20
)

// memKind is what a buffer's memory is for, which decides its memory type.
type memKind int

const (
	// memDevice is device-local memory, for tensors.
	memDevice memKind = iota
	// memUpload is host-visible, coherent memory that the host writes and
	// the device reads once: staging buffers for uploads, and params.
	memUpload
	// memReadback is host-visible, coherent memory, cached if possible,
	// that the device writes and the host reads.
	memReadback
)

// allocation is a range of device memory.
type allocation struct {
	mem    vk.DeviceMemory
	offset uint64
	size   uint64
	// block is the block it's part of, or nil if it's dedicated.
	block *memBlock
	// mapped is the host address of the range, for host-visible memory.
	mapped unsafe.Pointer
}

// memBlock is a block of memory that allocations are taken from.
type memBlock struct {
	pool   *memPool
	mem    vk.DeviceMemory
	size   uint64
	mapped unsafe.Pointer
	// free are the free ranges, sorted by offset, none adjacent.
	free []span
	used uint64
}

type span struct{ offset, size uint64 }

// memPool holds the blocks of one memory type.
type memPool struct {
	typ    uint32
	host   bool
	blocks []*memBlock
}

// allocator allocates device memory.
type allocator struct {
	dev   *device
	pools map[uint32]*memPool
}

func newAllocator(dev *device) *allocator {
	return &allocator{dev: dev, pools: map[uint32]*memPool{}}
}

// errOutOfMemory is wrapped by the errors for allocations that the device
// has no memory for.
var errOutOfMemory = errors.New("out of GPU memory")

// memoryType chooses the memory type for kind among typeBits.
func (a *allocator) memoryType(kind memKind, typeBits uint32) (uint32, error) {
	mp := &a.dev.memProps
	var required, preferred, avoided vk.Flags
	switch kind {
	case memDevice:
		required, avoided = vk.MemoryPropertyDeviceLocalBit, vk.MemoryPropertyHostVisibleBit
	case memUpload:
		required, avoided = vk.MemoryPropertyHostVisibleBit|vk.MemoryPropertyHostCoherentBit, vk.MemoryPropertyDeviceLocalBit
	case memReadback:
		required, preferred = vk.MemoryPropertyHostVisibleBit|vk.MemoryPropertyHostCoherentBit, vk.MemoryPropertyHostCachedBit
	}
	best, bestScore := uint32(0), -1
	for i := range mp.MemoryTypeCount {
		if typeBits&(1<<i) == 0 {
			continue
		}
		f := mp.MemoryTypes[i].PropertyFlags
		if f&required != required {
			continue
		}
		score := 1
		if f&preferred == preferred {
			score += 2
		}
		if f&avoided == 0 {
			score++
		}
		if score > bestScore {
			best, bestScore = i, score
		}
	}
	if bestScore < 0 {
		if kind == memDevice {
			// A device without device-local memory, if there is one, can
			// still use any memory.
			for i := range mp.MemoryTypeCount {
				if typeBits&(1<<i) != 0 {
					return i, nil
				}
			}
		}
		return 0, fmt.Errorf("no suitable memory type for kind %d among %#x", kind, typeBits)
	}
	return best, nil
}

// allocate allocates memory for buf, and binds it.
func (a *allocator) allocate(buf vk.Buffer, kind memKind) (allocation, error) {
	req := a.dev.d.GetBufferMemoryRequirements(buf)
	typ, err := a.memoryType(kind, req.MemoryTypeBits)
	if err != nil {
		return allocation{}, err
	}
	pool := a.pools[typ]
	if pool == nil {
		host := a.dev.memProps.MemoryTypes[typ].PropertyFlags&vk.MemoryPropertyHostVisibleBit != 0
		pool = &memPool{typ: typ, host: host}
		a.pools[typ] = pool
	}

	var al allocation
	if uint64(req.Size) >= dedicatedMin {
		al, err = a.dedicated(pool, buf, uint64(req.Size))
	} else {
		al, err = a.suballocate(pool, uint64(req.Size), uint64(req.Alignment))
	}
	if err != nil {
		return allocation{}, err
	}
	if err := a.dev.d.BindBufferMemory(buf, al.mem, vk.DeviceSize(al.offset)); err != nil {
		a.free(al)
		return allocation{}, err
	}
	return al, nil
}

// allocateMemory allocates size bytes of memory of pool's type, mapping it
// if it's host-visible.
func (a *allocator) allocateMemory(pool *memPool, size uint64, dedicated vk.Buffer) (vk.DeviceMemory, unsafe.Pointer, error) {
	info := &vk.MemoryAllocateInfo{
		SType:           vk.StructureTypeMemoryAllocateInfo,
		AllocationSize:  vk.DeviceSize(size),
		MemoryTypeIndex: pool.typ,
	}
	if dedicated != 0 {
		info.PNext = unsafe.Pointer(&vk.MemoryDedicatedAllocateInfo{
			SType:  vk.StructureTypeMemoryDedicatedAllocateInfo,
			Buffer: dedicated,
		})
	}
	mem, err := a.dev.d.AllocateMemory(info)
	if err != nil {
		var ve *vk.Error
		if errors.As(err, &ve) && (ve.Result == vk.ErrorOutOfDeviceMemory || ve.Result == vk.ErrorOutOfHostMemory) {
			return 0, nil, fmt.Errorf("%w: while allocating %d bytes: %w", errOutOfMemory, size, err)
		}
		return 0, nil, fmt.Errorf("while allocating %d bytes: %w", size, err)
	}
	var mapped unsafe.Pointer
	if pool.host {
		mapped, err = a.dev.d.MapMemory(mem, 0, vk.WholeSize)
		if err != nil {
			a.dev.d.FreeMemory(mem)
			return 0, nil, err
		}
	}
	return mem, mapped, nil
}

func (a *allocator) dedicated(pool *memPool, buf vk.Buffer, size uint64) (allocation, error) {
	mem, mapped, err := a.allocateMemory(pool, size, buf)
	if err != nil {
		return allocation{}, err
	}
	return allocation{mem: mem, size: size, mapped: mapped}, nil
}

func (a *allocator) suballocate(pool *memPool, size, align uint64) (allocation, error) {
	if align == 0 {
		align = 1
	}
	for _, b := range pool.blocks {
		if al, ok := b.take(size, align); ok {
			return al, nil
		}
	}
	mem, mapped, err := a.allocateMemory(pool, memBlockSize, 0)
	if err != nil {
		return allocation{}, err
	}
	b := &memBlock{pool: pool, mem: mem, size: memBlockSize, mapped: mapped, free: []span{{0, memBlockSize}}}
	pool.blocks = append(pool.blocks, b)
	al, _ := b.take(size, align)
	return al, nil
}

// take allocates size bytes aligned to align from b, first fit.
func (b *memBlock) take(size, align uint64) (allocation, bool) {
	for i, s := range b.free {
		start := (s.offset + align - 1) / align * align
		end := start + size
		if end > s.offset+s.size {
			continue
		}
		// Split s into what's before start and after end.
		var rest []span
		if start > s.offset {
			rest = append(rest, span{s.offset, start - s.offset})
		}
		if e := s.offset + s.size; e > end {
			rest = append(rest, span{end, e - end})
		}
		b.free = slices.Replace(b.free, i, i+1, rest...)
		b.used += size
		al := allocation{mem: b.mem, offset: start, size: size, block: b}
		if b.mapped != nil {
			al.mapped = unsafe.Add(b.mapped, start)
		}
		return al, true
	}
	return allocation{}, false
}

// free releases al.  The device must no longer use it.
func (a *allocator) free(al allocation) {
	b := al.block
	if b == nil {
		if al.mem != 0 {
			a.dev.d.FreeMemory(al.mem)
		}
		return
	}
	i, _ := slices.BinarySearchFunc(b.free, al.offset, func(s span, off uint64) int {
		switch {
		case s.offset < off:
			return -1
		case s.offset > off:
			return 1
		}
		return 0
	})
	b.free = slices.Insert(b.free, i, span{al.offset, al.size})
	// Merge with the neighbors.
	if i+1 < len(b.free) && b.free[i].offset+b.free[i].size == b.free[i+1].offset {
		b.free[i].size += b.free[i+1].size
		b.free = slices.Delete(b.free, i+1, i+2)
	}
	if i > 0 && b.free[i-1].offset+b.free[i-1].size == b.free[i].offset {
		b.free[i-1].size += b.free[i].size
		b.free = slices.Delete(b.free, i, i+1)
	}
	b.used -= al.size
	if b.used == 0 {
		// Keep one empty block per pool, so that a buffer freed and
		// allocated again and again doesn't allocate a block each time.
		empty := 0
		for _, o := range b.pool.blocks {
			if o.used == 0 {
				empty++
			}
		}
		if empty > 1 {
			b.pool.blocks = slices.DeleteFunc(b.pool.blocks, func(o *memBlock) bool { return o == b })
			a.dev.d.FreeMemory(b.mem)
		}
	}
}

// close frees every block.  Dedicated allocations must be freed first.
func (a *allocator) close() {
	for _, p := range a.pools {
		for _, b := range p.blocks {
			a.dev.d.FreeMemory(b.mem)
		}
		p.blocks = nil
	}
}

// vkBuffer is a buffer and its memory.
type vkBuffer struct {
	buf   vk.Buffer
	al    allocation
	size  uint64
	usage vk.Flags
}

// newVkBuffer creates a buffer of size bytes, with memory of the given kind.
func (a *allocator) newVkBuffer(size uint64, usage vk.Flags, kind memKind) (*vkBuffer, error) {
	buf, err := a.dev.d.CreateBuffer(&vk.BufferCreateInfo{
		SType:       vk.StructureTypeBufferCreateInfo,
		Size:        vk.DeviceSize(size),
		Usage:       usage,
		SharingMode: vk.SharingModeExclusive,
	})
	if err != nil {
		return nil, fmt.Errorf("while creating a buffer of %d bytes: %w", size, err)
	}
	al, err := a.allocate(buf, kind)
	if err != nil {
		a.dev.d.DestroyBuffer(buf)
		return nil, err
	}
	return &vkBuffer{buf: buf, al: al, size: size, usage: usage}, nil
}

// destroy destroys b and frees its memory.  The device must no longer use
// it.
func (a *allocator) destroy(b *vkBuffer) {
	a.dev.d.DestroyBuffer(b.buf)
	a.free(b.al)
}

// bytes returns b's memory, which must be host-visible, as a slice.
func (b *vkBuffer) bytes() []byte {
	return unsafe.Slice((*byte)(b.al.mapped), b.size)
}
