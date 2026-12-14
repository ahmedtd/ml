//go:build unix

package array

import (
	"bytes"
	"fmt"
	"os"
	"syscall"
	"unsafe"
)

// MappedSafeTensors is a safetensors file mapped into memory read-only, so
// that its tensors can be used in place, without copying them into the Go
// heap: for a model too large to hold twice, the file's pages are shared with
// the OS page cache, which the kernel can drop and re-read as needed.
type MappedSafeTensors struct {
	*SafeTensorsFile
	data []byte
}

// MapSafeTensors maps the safetensors file at path and parses its header.
// Close unmaps it, after which views from View16 and View8 must not be used.
func MapSafeTensors(path string) (*MappedSafeTensors, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	st, err := fh.Stat()
	if err != nil {
		return nil, err
	}
	if st.Size() == 0 {
		return nil, fmt.Errorf("%s is empty", path)
	}
	data, err := syscall.Mmap(int(fh.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("while mapping %s: %w", path, err)
	}
	f, err := OpenSafeTensors(bytes.NewReader(data))
	if err != nil {
		_ = syscall.Munmap(data)
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &MappedSafeTensors{SafeTensorsFile: f, data: data}, nil
}

// View16 returns the named tensor, which must be stored as F16 or BF16, as a
// slice of its raw bits in the mapped file, with the dtype's name.  The
// slice is read-only: writing to it faults.
func (m *MappedSafeTensors) View16(name string) ([]uint16, string, error) {
	info, ok := m.Tensors[name]
	if !ok {
		return nil, "", fmt.Errorf("no tensor named %q", name)
	}
	if info.DType != "F16" && info.DType != "BF16" {
		return nil, "", fmt.Errorf("tensor %q is %s, not F16 or BF16", name, info.DType)
	}
	begin := m.dataStart + int64(info.DataOffsets[0])
	end := m.dataStart + int64(info.DataOffsets[1])
	if end > int64(len(m.data)) {
		return nil, "", fmt.Errorf("tensor %q extends past the end of the file", name)
	}
	if begin%2 != 0 {
		// The bits can be read, but not viewed as uint16s in place.
		bits, dtype, err := m.Read16(name)
		return bits, dtype, err
	}
	if begin == end {
		return []uint16{}, info.DType, nil
	}
	b := m.data[begin:end]
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), len(b)/2), info.DType, nil
}

// View32 returns the named tensor, which must be stored as F32, as a slice
// of its values in the mapped file.  The slice is read-only: writing to it
// faults.
func (m *MappedSafeTensors) View32(name string) ([]float32, error) {
	info, ok := m.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("no tensor named %q", name)
	}
	if info.DType != "F32" {
		return nil, fmt.Errorf("tensor %q is %s, not F32", name, info.DType)
	}
	begin := m.dataStart + int64(info.DataOffsets[0])
	end := m.dataStart + int64(info.DataOffsets[1])
	if end > int64(len(m.data)) {
		return nil, fmt.Errorf("tensor %q extends past the end of the file", name)
	}
	if begin%4 != 0 {
		a, err := m.ReadAF32(name)
		if err != nil {
			return nil, err
		}
		return a.V, nil
	}
	if begin == end {
		return []float32{}, nil
	}
	b := m.data[begin:end]
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4), nil
}

// View8 returns the named tensor, which must be stored as F8_E4M3, as a slice
// of its raw bits in the mapped file.  The slice is read-only: writing to it
// faults.
func (m *MappedSafeTensors) View8(name string) ([]uint8, error) {
	info, ok := m.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("no tensor named %q", name)
	}
	if info.DType != "F8_E4M3" {
		return nil, fmt.Errorf("tensor %q is %s, not F8_E4M3", name, info.DType)
	}
	begin := m.dataStart + int64(info.DataOffsets[0])
	end := m.dataStart + int64(info.DataOffsets[1])
	if end > int64(len(m.data)) {
		return nil, fmt.Errorf("tensor %q extends past the end of the file", name)
	}
	return m.data[begin:end:end], nil
}

// Close unmaps the file.
func (m *MappedSafeTensors) Close() error {
	if m.data == nil {
		return nil
	}
	err := syscall.Munmap(m.data)
	m.data = nil
	return err
}
