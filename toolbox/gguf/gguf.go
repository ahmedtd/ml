//go:build unix

// Package gguf reads GGUF files, llama.cpp's format for models: metadata, as
// key-value pairs, and tensors, which may be quantized.  The file is mapped
// into memory, and tensors are dequantized to float32 as they're read.
package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"
	"syscall"

	"github.com/ahmedtd/ml/toolbox/array"
)

// File is a GGUF file mapped into memory.
type File struct {
	Version uint32
	// KV is the metadata.  Integers are int64, floats float64, and arrays
	// []int64, []float64, []bool or []string.
	KV map[string]any
	// Tensors are the tensors' descriptions, by name.
	Tensors map[string]TensorInfo

	data      []byte // the whole file, mapped
	dataStart int
}

// TensorInfo describes a tensor.
type TensorInfo struct {
	// Dims are GGML's dimensions, innermost (contiguous) first: the reverse
	// of PyTorch's shape.  See Shape.
	Dims   []int
	Type   Type
	Offset int // from the start of the tensor data
}

// Shape returns the tensor's shape in PyTorch's order, outermost first.
func (t TensorInfo) Shape() []int {
	s := slices.Clone(t.Dims)
	slices.Reverse(s)
	return s
}

// Elements returns the number of values in the tensor.
func (t TensorInfo) Elements() int {
	n := 1
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// Type is a tensor's GGML type.
type Type uint32

const (
	F32  Type = 0
	F16  Type = 1
	Q4_0 Type = 2
	Q4_1 Type = 3
	Q5_0 Type = 6
	Q5_1 Type = 7
	Q8_0 Type = 8
	Q2_K Type = 10
	Q3_K Type = 11
	Q4_K Type = 12
	Q5_K Type = 13
	Q6_K Type = 14
	BF16 Type = 30
)

var typeNames = map[Type]string{F32: "F32", F16: "F16", Q4_0: "Q4_0", Q4_1: "Q4_1", Q5_0: "Q5_0", Q5_1: "Q5_1", Q8_0: "Q8_0", Q2_K: "Q2_K", Q3_K: "Q3_K", Q4_K: "Q4_K", Q5_K: "Q5_K", Q6_K: "Q6_K", BF16: "BF16"}

func (t Type) String() string {
	if s, ok := typeNames[t]; ok {
		return s
	}
	return fmt.Sprintf("type %d", uint32(t))
}

// layout returns the number of values in a block of the type, and its size
// in bytes, for the types that can be read.
func (t Type) layout() (values, bytes int, ok bool) {
	switch t {
	case F32:
		return 1, 4, true
	case F16, BF16:
		return 1, 2, true
	case Q8_0:
		return 32, 34, true
	case Q4_K:
		return 256, 144, true
	case Q5_K:
		return 256, 176, true
	case Q6_K:
		return 256, 210, true
	}
	return 0, 0, false
}

// Open maps the GGUF file at path and parses its header.  Close unmaps it.
func Open(path string) (*File, error) {
	fh, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	st, err := fh.Stat()
	if err != nil {
		return nil, err
	}
	if st.Size() < 24 {
		return nil, fmt.Errorf("%s is too small to be a GGUF file", path)
	}
	data, err := syscall.Mmap(int(fh.Fd()), 0, int(st.Size()), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return nil, fmt.Errorf("while mapping %s: %w", path, err)
	}
	f := &File{data: data, KV: map[string]any{}, Tensors: map[string]TensorInfo{}}
	if err := f.parse(); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return f, nil
}

// Close unmaps the file.
func (f *File) Close() error {
	if f.data == nil {
		return nil
	}
	err := syscall.Munmap(f.data)
	f.data = nil
	return err
}

// reader reads the header, failing on its first error.
type reader struct {
	b   []byte
	pos int
	err error
}

func (r *reader) next(n int) []byte {
	if r.err != nil {
		return nil
	}
	if n < 0 || r.pos+n > len(r.b) {
		r.err = fmt.Errorf("header ends early, at byte %d", r.pos)
		return nil
	}
	b := r.b[r.pos : r.pos+n]
	r.pos += n
	return b
}

func (r *reader) u32() uint32 {
	if b := r.next(4); b != nil {
		return binary.LittleEndian.Uint32(b)
	}
	return 0
}

func (r *reader) u64() uint64 {
	if b := r.next(8); b != nil {
		return binary.LittleEndian.Uint64(b)
	}
	return 0
}

// count reads a count of things that take at least min bytes each, and
// checks that there's room for them.
func (r *reader) count(min int) int {
	n := r.u64()
	if r.err == nil && n > uint64(len(r.b)-r.pos)/uint64(min) {
		r.err = fmt.Errorf("count %d at byte %d is too large", n, r.pos-8)
	}
	return int(n)
}

func (r *reader) str() string { return string(r.next(r.count(1))) }

// Value types in the metadata.
const (
	kvU8, kvI8, kvU16, kvI16, kvU32, kvI32, kvF32, kvBool, kvString, kvArray, kvU64, kvI64, kvF64 = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
)

// scalar reads a scalar of type t: an int64, float64, bool or string.
func (r *reader) scalar(t uint32) any {
	switch t {
	case kvU8:
		if b := r.next(1); b != nil {
			return int64(b[0])
		}
	case kvI8:
		if b := r.next(1); b != nil {
			return int64(int8(b[0]))
		}
	case kvU16:
		if b := r.next(2); b != nil {
			return int64(binary.LittleEndian.Uint16(b))
		}
	case kvI16:
		if b := r.next(2); b != nil {
			return int64(int16(binary.LittleEndian.Uint16(b)))
		}
	case kvU32:
		return int64(r.u32())
	case kvI32:
		return int64(int32(r.u32()))
	case kvU64:
		return int64(r.u64())
	case kvI64:
		return int64(r.u64())
	case kvF32:
		return float64(math.Float32frombits(r.u32()))
	case kvF64:
		return math.Float64frombits(r.u64())
	case kvBool:
		if b := r.next(1); b != nil {
			return b[0] != 0
		}
	case kvString:
		return r.str()
	default:
		if r.err == nil {
			r.err = fmt.Errorf("unknown value type %d", t)
		}
	}
	return nil
}

func (r *reader) value(t uint32) any {
	if t != kvArray {
		return r.scalar(t)
	}
	et := r.u32()
	n := r.count(1)
	if r.err != nil {
		return nil
	}
	switch et {
	case kvString:
		out := make([]string, 0, n)
		for range n {
			out = append(out, r.str())
		}
		return out
	case kvBool:
		out := make([]bool, 0, n)
		for range n {
			b, _ := r.scalar(et).(bool)
			out = append(out, b)
		}
		return out
	case kvF32, kvF64:
		out := make([]float64, 0, n)
		for range n {
			x, _ := r.scalar(et).(float64)
			out = append(out, x)
		}
		return out
	case kvArray:
		r.err = fmt.Errorf("nested arrays aren't supported")
		return nil
	default:
		out := make([]int64, 0, n)
		for range n {
			x, _ := r.scalar(et).(int64)
			out = append(out, x)
		}
		return out
	}
}

func (f *File) parse() error {
	r := &reader{b: f.data}
	if string(r.next(4)) != "GGUF" {
		return fmt.Errorf("not a GGUF file")
	}
	f.Version = r.u32()
	if f.Version != 2 && f.Version != 3 {
		return fmt.Errorf("GGUF version %d isn't supported", f.Version)
	}
	nTensors := r.count(1)
	nKV := r.count(1)
	for range nKV {
		key := r.str()
		f.KV[key] = r.value(r.u32())
	}
	type entry struct {
		name string
		info TensorInfo
	}
	var entries []entry
	for range nTensors {
		name := r.str()
		nd := r.u32()
		if nd > 8 {
			return fmt.Errorf("tensor %q has %d dimensions", name, nd)
		}
		info := TensorInfo{Dims: make([]int, nd)}
		for i := range info.Dims {
			d := r.u64()
			if d > math.MaxInt32 {
				return fmt.Errorf("tensor %q has dimension %d", name, d)
			}
			info.Dims[i] = int(d)
		}
		info.Type = Type(r.u32())
		off := r.u64()
		if r.err != nil {
			return r.err
		}
		if off > uint64(len(f.data)) {
			return fmt.Errorf("tensor %q starts past the end of the file", name)
		}
		info.Offset = int(off)
		if _, dup := f.Tensors[name]; dup {
			return fmt.Errorf("tensor %q appears twice", name)
		}
		f.Tensors[name] = info
		entries = append(entries, entry{name, info})
	}
	if r.err != nil {
		return r.err
	}
	align := 32
	if a, ok := f.KV["general.alignment"].(int64); ok {
		if a <= 0 || a > 1<<20 {
			return fmt.Errorf("alignment %d", a)
		}
		align = int(a)
	}
	f.dataStart = (r.pos + align - 1) / align * align
	// Check that the tensors of known types are inside the file.
	for _, e := range entries {
		if size, ok := e.info.size(); ok && f.dataStart+e.info.Offset+size > len(f.data) {
			return fmt.Errorf("tensor %q extends past the end of the file", e.name)
		}
	}
	return nil
}

// size returns the tensor's size in bytes, if its type can be read.
func (t TensorInfo) size() (int, bool) {
	values, bytes, ok := t.Type.layout()
	if !ok || len(t.Dims) == 0 || t.Dims[0]%values != 0 {
		return 0, false
	}
	return t.Elements() / values * bytes, true
}

// String returns a string from the metadata.
func (f *File) String(key string) (string, bool) {
	s, ok := f.KV[key].(string)
	return s, ok
}

// Int returns an integer from the metadata.
func (f *File) Int(key string) (int, bool) {
	n, ok := f.KV[key].(int64)
	return int(n), ok
}

// Float returns a number from the metadata, which may be an integer.
func (f *File) Float(key string) (float64, bool) {
	switch x := f.KV[key].(type) {
	case float64:
		return x, true
	case int64:
		return float64(x), true
	}
	return 0, false
}

// Raw returns the bytes of a tensor that can be read.
func (f *File) Raw(name string) ([]byte, TensorInfo, error) {
	info, ok := f.Tensors[name]
	if !ok {
		return nil, info, fmt.Errorf("no tensor named %q", name)
	}
	size, ok := info.size()
	if !ok {
		return nil, info, fmt.Errorf("tensor %q is %v%v, which can't be read", name, info.Type, info.Dims)
	}
	start := f.dataStart + info.Offset
	return f.data[start : start+size : start+size], info, nil
}

// ReadF32 returns a tensor's values, dequantized.
func (f *File) ReadF32(name string) ([]float32, TensorInfo, error) {
	_, info, err := f.Raw(name)
	if err != nil {
		return nil, info, err
	}
	out := make([]float32, info.Elements())
	if err := f.Rows(name, 0, info.Elements()/info.Dims[0], out); err != nil {
		return nil, info, err
	}
	return out, info, nil
}

// Rows dequantizes rows [i, i+n) of a tensor, a row being Dims[0] values,
// into dst.  Large reads are spread over GOMAXPROCS goroutines.
func (f *File) Rows(name string, i, n int, dst []float32) error {
	return f.rows(name, i, n, len(dst), func(b []byte, t Type, lo, hi, cols int) error {
		return dequantize(t, b, dst[lo*cols:hi*cols])
	})
}

// RowsBF16 is Rows, rounding the values to bfloat16 (see array.F32ToBF16).
func (f *File) RowsBF16(name string, i, n int, dst []uint16) error {
	return f.rows(name, i, n, len(dst), func(b []byte, t Type, lo, hi, cols int) error {
		tmp := make([]float32, (hi-lo)*cols)
		if err := dequantize(t, b, tmp); err != nil {
			return err
		}
		array.F32ToBF16(dst[lo*cols:hi*cols], tmp)
		return nil
	})
}

// rows checks a read of rows [i, i+n) into size values, and calls decode
// for parts of it, rows [lo, hi) of the read, in parallel.  b are those
// rows' bytes.
func (f *File) rows(name string, i, n, size int, decode func(b []byte, t Type, lo, hi, cols int) error) error {
	b, info, err := f.Raw(name)
	if err != nil {
		return err
	}
	cols := info.Dims[0]
	if i < 0 || n < 0 || i+n > info.Elements()/cols {
		return fmt.Errorf("tensor %q has no rows %d to %d", name, i, i+n)
	}
	if size != n*cols {
		return fmt.Errorf("tensor %q: %d values don't hold %d rows of %d", name, size, n, cols)
	}
	values, bytes, _ := info.Type.layout()
	rowBytes := cols / values * bytes
	b = b[i*rowBytes : (i+n)*rowBytes]
	workers := max(1, min(runtime.GOMAXPROCS(0), n, size/(1<<16)+1))
	var wg sync.WaitGroup
	errs := make([]error, workers)
	for w := range workers {
		lo, hi := n*w/workers, n*(w+1)/workers
		wg.Go(func() {
			errs[w] = decode(b[lo*rowBytes:hi*rowBytes], info.Type, lo, hi, cols)
		})
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return fmt.Errorf("tensor %q: %w", name, err)
	}
	return nil
}
