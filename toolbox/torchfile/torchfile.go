// Package torchfile reads the tensors in PyTorch's own files, written by
// torch.save and usually named .pt, .pth or .bin.
//
// The files hold a pickle, which in Python can run any code when it's loaded.
// This package interprets the few pickle operations that PyTorch's state
// dicts need, and builds only tensors and plain containers: a file that asks
// for anything else is an error.
package torchfile

import (
	"archive/zip"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"unsafe"

	"github.com/ahmedtd/ml/toolbox/array"
)

// maxPickleLen limits the size of the pickle, which has the tensors' names
// and shapes but not their values.
const maxPickleLen = 100 << 20

// File is a PyTorch file whose pickle has been read.  Tensors' values are
// read on demand.
type File struct {
	// Tensors are the file's tensors, by name.  A tensor in nested dicts or
	// lists is named by its keys and indices joined with dots, such as
	// "decoder.layers.0.weight".  If the file is just a tensor, its name is
	// "".  Anything in the file that isn't a tensor is left out.
	Tensors map[string]TensorInfo

	r io.ReaderAt
}

// TensorInfo describes a tensor.
type TensorInfo struct {
	// DType is the type of the elements, named as in safetensors, such as
	// "F32" or "I64".
	DType string
	Shape []int

	strides []int // in elements
	start   int64 // of the first element, in the file
}

// Elements returns the number of values in the tensor.
func (t TensorInfo) Elements() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// storageDTypes are the types of the elements of PyTorch's storage classes.
var storageDTypes = map[string]dtype{
	"DoubleStorage":   {"F64", 8},
	"FloatStorage":    {"F32", 4},
	"HalfStorage":     {"F16", 2},
	"BFloat16Storage": {"BF16", 2},
	"LongStorage":     {"I64", 8},
	"IntStorage":      {"I32", 4},
	"ShortStorage":    {"I16", 2},
	"CharStorage":     {"I8", 1},
	"ByteStorage":     {"U8", 1},
	"BoolStorage":     {"BOOL", 1},
}

type dtype struct {
	name string
	size int
}

// Open reads the structure of the PyTorch file in r, which is size bytes
// long.  r must stay open while tensors are read.
func Open(r io.ReaderAt, size int64) (*File, error) {
	z, err := zip.NewReader(r, size)
	if err != nil {
		return nil, fmt.Errorf("not a PyTorch file in the zip format, torch.save's since PyTorch 1.6: %w", err)
	}
	// Everything is in one directory, whose name varies.
	entries := map[string]*zip.File{}
	root := ""
	for _, e := range z.File {
		entries[e.Name] = e
		if dir, ok := strings.CutSuffix(e.Name, "/data.pkl"); ok && !strings.Contains(dir, "/") {
			root = dir
		}
	}
	pkl, ok := entries[root+"/data.pkl"]
	if !ok {
		return nil, errors.New("not a PyTorch file: it has no data.pkl")
	}
	if e, ok := entries[root+"/byteorder"]; ok {
		order, err := readEntry(e, 16)
		if err != nil {
			return nil, err
		}
		if string(order) != "little" {
			return nil, fmt.Errorf("the byte order is %q; only little is supported", order)
		}
	}
	pickle, err := readEntry(pkl, maxPickleLen)
	if err != nil {
		return nil, err
	}

	u := &unpickler{in: pickle, storage: func(key string) (start, n int64, err error) {
		e, ok := entries[root+"/data/"+key]
		if !ok {
			return 0, 0, fmt.Errorf("the file has no storage %q", key)
		}
		if e.Method != zip.Store {
			return 0, 0, fmt.Errorf("storage %q is compressed", key)
		}
		start, err = e.DataOffset()
		if err != nil {
			return 0, 0, fmt.Errorf("storage %q: %w", key, err)
		}
		if e.UncompressedSize64 > uint64(size) || start+int64(e.UncompressedSize64) > size {
			return 0, 0, fmt.Errorf("storage %q goes past the end of the file", key)
		}
		return start, int64(e.UncompressedSize64), nil
	}}
	v, err := u.run()
	if err != nil {
		return nil, fmt.Errorf("while reading data.pkl: %w", err)
	}
	f := &File{Tensors: map[string]TensorInfo{}, r: r}
	c := collector{out: f.Tensors}
	if err := c.collect("", v, 0); err != nil {
		return nil, err
	}
	return f, nil
}

func readEntry(e *zip.File, limit int64) ([]byte, error) {
	rc, err := e.Open()
	if err != nil {
		return nil, fmt.Errorf("%s: %w", e.Name, err)
	}
	defer rc.Close()
	data, err := io.ReadAll(io.LimitReader(rc, limit+1))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", e.Name, err)
	}
	if int64(len(data)) > limit {
		return nil, fmt.Errorf("%s is more than %d bytes", e.Name, limit)
	}
	return data, nil
}

// collector finds the tensors in an unpickled value.  Its limits are for
// malicious files: containers can be shared, so a small pickle can describe
// an exponentially large tree, or a cycle.
type collector struct {
	out     map[string]TensorInfo
	visited int
}

const (
	maxDepth   = 64
	maxVisited = 1 << 20
)

func (c *collector) collect(name string, v any, depth int) error {
	c.visited++
	if depth > maxDepth || c.visited > maxVisited {
		return errors.New("the file's containers are nested too deeply, or have too many items")
	}
	sub := func(key any, v any) error {
		k := fmt.Sprint(key)
		if depth > 0 {
			k = name + "." + k
		}
		return c.collect(k, v, depth+1)
	}
	items := func(vs []any) error {
		for i, v := range vs {
			if err := sub(i, v); err != nil {
				return err
			}
		}
		return nil
	}
	switch v := v.(type) {
	case TensorInfo:
		if _, ok := c.out[name]; ok {
			return fmt.Errorf("the file has two tensors that would be named %q", name)
		}
		c.out[name] = v
	case dict:
		for key, v := range v {
			if err := sub(key, v); err != nil {
				return err
			}
		}
	case *list:
		return items(v.items)
	case tuple:
		return items(v)
	}
	return nil
}

// Names returns the names of all tensors in the file, sorted.
func (f *File) Names() []string {
	names := make([]string, 0, len(f.Tensors))
	for name := range f.Tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// ReadAF32 reads the named tensor, converting F16, BF16 and F64 to float32.
func (f *File) ReadAF32(name string) (*array.AF32, error) {
	t, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("no tensor named %q", name)
	}
	n := t.Elements()
	if n == 0 {
		return nil, fmt.Errorf("tensor %q has zero elements (shape %v), which AF32 cannot represent", name, t.Shape)
	}
	// The part of the storage that the tensor covers, which has gaps or is
	// out of order if the tensor is a view, such as a transpose.
	span := t.span()
	var vals []float32
	var err error
	// Like the rest of the toolbox, this assumes a little-endian host.
	switch t.DType {
	case "F32":
		vals, err = read[float32](f, t, span)
	case "F16", "BF16":
		var raw []uint16
		if raw, err = read[uint16](f, t, span); err == nil {
			vals = make([]float32, span)
			if t.DType == "F16" {
				array.F16ToF32(vals, raw)
			} else {
				array.BF16ToF32(vals, raw)
			}
		}
	case "F64":
		var raw []float64
		if raw, err = read[float64](f, t, span); err == nil {
			vals = make([]float32, span)
			for i, v := range raw {
				vals[i] = float32(v)
			}
		}
	default:
		return nil, fmt.Errorf("tensor %q has unsupported dtype %s", name, t.DType)
	}
	if err != nil {
		return nil, fmt.Errorf("while reading tensor %q: %w", name, err)
	}
	if !t.contiguous() {
		vals = gather(vals, t.Shape, t.strides, n)
	}
	return &array.AF32{V: vals, Shape: slices.Clone(t.Shape)}, nil
}

// read reads the n elements of the file from t's first.
func read[T float32 | float64 | uint16](f *File, t TensorInfo, n int) ([]T, error) {
	vals := make([]T, n)
	b := unsafe.Slice((*byte)(unsafe.Pointer(&vals[0])), n*int(unsafe.Sizeof(vals[0])))
	_, err := f.r.ReadAt(b, t.start)
	if err == io.EOF {
		// newTensor checked that the tensor is in the file, so this is
		// either a full read up to its end or a file that has shrunk.
		if m, _ := f.r.ReadAt(b[len(b)-1:], t.start+int64(len(b)-1)); m == 1 {
			err = nil
		}
	}
	return vals, err
}

// span returns the number of elements from the tensor's first to its last in
// storage.
func (t TensorInfo) span() int {
	span := 1
	for i, d := range t.Shape {
		span += (d - 1) * t.strides[i]
	}
	return span
}

// contiguous reports whether the elements are in row-major order in storage.
func (t TensorInfo) contiguous() bool {
	want := 1
	for i := len(t.Shape) - 1; i >= 0; i-- {
		if t.Shape[i] != 1 && t.strides[i] != want {
			return false
		}
		want *= t.Shape[i]
	}
	return true
}

// gather returns the n elements of a strided tensor in row-major order.
func gather(src []float32, shape, strides []int, n int) []float32 {
	out := make([]float32, 0, n)
	idx := make([]int, len(shape))
	at := 0
	for {
		out = append(out, src[at])
		d := len(shape) - 1
		for ; d >= 0; d-- {
			idx[d]++
			at += strides[d]
			if idx[d] < shape[d] {
				break
			}
			at -= idx[d] * strides[d]
			idx[d] = 0
		}
		if d < 0 {
			return out
		}
	}
}

// The values that an unpickler makes, besides nil, bool, int64, float64,
// string and TensorInfo.
type (
	dict  map[any]any // keys are bool, int64 or string
	list  struct{ items []any }
	tuple []any
	// global is a Python class or function, as "module name".
	global  string
	storage struct {
		dtype dtype
		start int64 // in the file
		n     int64 // elements
	}
)

// unpickler interprets a pickle: a program for a stack machine.
type unpickler struct {
	in  []byte
	pos int
	// storage finds a tensor storage's bytes in the file.
	storage func(key string) (start, n int64, err error)

	stack []any
	marks []int // the stack's height at each mark
	memo  map[uint32]any
}

// next returns the next n bytes of the pickle.
func (u *unpickler) next(n int) ([]byte, error) {
	if n < 0 || n > len(u.in)-u.pos {
		return nil, io.ErrUnexpectedEOF
	}
	b := u.in[u.pos : u.pos+n]
	u.pos += n
	return b, nil
}

// uint reads an n-byte little-endian integer.
func (u *unpickler) uint(n int) (uint32, error) {
	b, err := u.next(n)
	if err != nil {
		return 0, err
	}
	var full [4]byte
	copy(full[:], b)
	return binary.LittleEndian.Uint32(full[:]), nil
}

// line reads up to a newline.
func (u *unpickler) line() (string, error) {
	i := slices.Index(u.in[u.pos:], '\n')
	if i < 0 {
		return "", io.ErrUnexpectedEOF
	}
	s := string(u.in[u.pos : u.pos+i])
	u.pos += i + 1
	return s, nil
}

func (u *unpickler) push(v any) { u.stack = append(u.stack, v) }

// pop removes the top n values from the stack, down to at most the last
// mark, and returns them.
func (u *unpickler) pop(n int) ([]any, error) {
	base := 0
	if len(u.marks) > 0 {
		base = u.marks[len(u.marks)-1]
	}
	if len(u.stack)-n < base {
		return nil, errors.New("the stack is empty")
	}
	vs := slices.Clone(u.stack[len(u.stack)-n:])
	u.stack = u.stack[:len(u.stack)-n]
	return vs, nil
}

// popMark removes the values above the last mark, and the mark.
func (u *unpickler) popMark() ([]any, error) {
	if len(u.marks) == 0 {
		return nil, errors.New("there's no mark")
	}
	m := u.marks[len(u.marks)-1]
	vs, err := u.pop(len(u.stack) - m)
	u.marks = u.marks[:len(u.marks)-1]
	return vs, err
}

// top returns the top of the stack, leaving it there.
func (u *unpickler) top() (any, error) {
	vs, err := u.pop(1)
	if err != nil {
		return nil, err
	}
	u.push(vs[0])
	return vs[0], nil
}

// run runs the pickle, and returns its value.
func (u *unpickler) run() (any, error) {
	u.memo = map[uint32]any{}
	for {
		at := u.pos
		op, err := u.next(1)
		if err != nil {
			return nil, err
		}
		if op[0] == '.' { // STOP
			vs, err := u.pop(1)
			if err != nil {
				return nil, err
			}
			return vs[0], nil
		}
		if err := u.step(op[0]); err != nil {
			return nil, fmt.Errorf("opcode %q at byte %d: %w", op[0], at, err)
		}
	}
}

// step runs one operation.  The operations are those of pickle protocol 2,
// torch.save's default, that data (rather than classes) is made of; see
// Python's pickletools for their definitions.
func (u *unpickler) step(op byte) error {
	switch op {
	case 0x80: // PROTO
		v, err := u.uint(1)
		if err == nil && v != 2 {
			err = fmt.Errorf("pickle protocol %d; only 2 is supported", v)
		}
		return err

	case '(': // MARK
		u.marks = append(u.marks, len(u.stack))
	case 'N': // NONE
		u.push(nil)
	case 0x88: // NEWTRUE
		u.push(true)
	case 0x89: // NEWFALSE
		u.push(false)

	case 'K', 'M', 'J': // BININT1, BININT2, BININT
		n := map[byte]int{'K': 1, 'M': 2, 'J': 4}[op]
		v, err := u.uint(n)
		if err != nil {
			return err
		}
		if op == 'J' {
			u.push(int64(int32(v)))
		} else {
			u.push(int64(v))
		}
	case 0x8a: // LONG1
		n, err := u.uint(1)
		if err != nil {
			return err
		}
		b, err := u.next(int(n))
		if err != nil {
			return err
		}
		if n > 8 {
			return fmt.Errorf("an integer of %d bytes is too big", n)
		}
		var full [8]byte
		if n > 0 && b[n-1]&0x80 != 0 {
			full = [8]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}
		}
		copy(full[:], b)
		u.push(int64(binary.LittleEndian.Uint64(full[:])))
	case 'G': // BINFLOAT
		b, err := u.next(8)
		if err != nil {
			return err
		}
		u.push(math.Float64frombits(binary.BigEndian.Uint64(b)))
	case 'X': // BINUNICODE
		n, err := u.uint(4)
		if err != nil {
			return err
		}
		b, err := u.next(int(n))
		if err != nil {
			return err
		}
		u.push(string(b))

	case ')': // EMPTY_TUPLE
		u.push(tuple{})
	case 0x85, 0x86, 0x87: // TUPLE1, TUPLE2, TUPLE3
		vs, err := u.pop(int(op-0x85) + 1)
		if err != nil {
			return err
		}
		u.push(tuple(vs))
	case 't': // TUPLE
		vs, err := u.popMark()
		if err != nil {
			return err
		}
		u.push(tuple(vs))

	case ']': // EMPTY_LIST
		u.push(&list{})
	case 'a', 'e': // APPEND, APPENDS
		vs, err := u.args(op == 'e', 1)
		if err != nil {
			return err
		}
		v, err := u.top()
		if err != nil {
			return err
		}
		l, ok := v.(*list)
		if !ok {
			return fmt.Errorf("appending to a %T", v)
		}
		l.items = append(l.items, vs...)

	case '}': // EMPTY_DICT
		u.push(dict{})
	case 's', 'u': // SETITEM, SETITEMS
		vs, err := u.args(op == 'u', 2)
		if err != nil {
			return err
		}
		v, err := u.top()
		if err != nil {
			return err
		}
		d, ok := v.(dict)
		if !ok || len(vs)%2 != 0 {
			return fmt.Errorf("setting %d keys and values in a %T", len(vs), v)
		}
		for i := 0; i < len(vs); i += 2 {
			switch vs[i].(type) {
			case bool, int64, string:
				d[vs[i]] = vs[i+1]
			default:
				return fmt.Errorf("a dict key is a %T", vs[i])
			}
		}

	case 'q', 'r': // BINPUT, LONG_BINPUT
		i, err := u.uint(map[byte]int{'q': 1, 'r': 4}[op])
		if err != nil {
			return err
		}
		v, err := u.top()
		if err != nil {
			return err
		}
		u.memo[i] = v
	case 'h', 'j': // BINGET, LONG_BINGET
		i, err := u.uint(map[byte]int{'h': 1, 'j': 4}[op])
		if err != nil {
			return err
		}
		v, ok := u.memo[i]
		if !ok {
			return fmt.Errorf("nothing was memoized as %d", i)
		}
		u.push(v)

	case 'c': // GLOBAL
		module, err := u.line()
		if err != nil {
			return err
		}
		name, err := u.line()
		if err != nil {
			return err
		}
		u.push(global(module + " " + name))
	case 'Q': // BINPERSID
		vs, err := u.pop(1)
		if err != nil {
			return err
		}
		s, err := u.loadStorage(vs[0])
		if err != nil {
			return err
		}
		u.push(s)
	case 'R', 0x81: // REDUCE, NEWOBJ
		vs, err := u.pop(2)
		if err != nil {
			return err
		}
		v, err := call(vs[0], vs[1])
		if err != nil {
			return err
		}
		u.push(v)
	case 'b': // BUILD
		// This sets attributes on the object below the top.  State dicts
		// have one, _metadata, of versions, which isn't needed.
		if _, err := u.pop(1); err != nil {
			return err
		}
		v, err := u.top()
		if err != nil {
			return err
		}
		if _, ok := v.(dict); !ok {
			return fmt.Errorf("setting attributes on a %T", v)
		}

	default:
		return errors.New("unsupported operation")
	}
	return nil
}

// args returns an operation's arguments: everything above the mark, or else
// the top n values.
func (u *unpickler) args(mark bool, n int) ([]any, error) {
	if mark {
		return u.popMark()
	}
	return u.pop(n)
}

// loadStorage finds the storage that a persistent ID refers to: a tuple
// ("storage", class, key, device, elements).
func (u *unpickler) loadStorage(id any) (storage, error) {
	t, _ := id.(tuple)
	if len(t) != 5 || t[0] != "storage" {
		return storage{}, fmt.Errorf("persistent ID %v isn't a storage", id)
	}
	class, _ := t[1].(global)
	name, ok := strings.CutPrefix(string(class), "torch ")
	dt, known := storageDTypes[name]
	if !ok || !known {
		return storage{}, fmt.Errorf("unsupported storage type %v", t[1])
	}
	key, ok := t[2].(string)
	if !ok {
		return storage{}, fmt.Errorf("a storage's key is a %T", t[2])
	}
	start, n, err := u.storage(key)
	if err != nil {
		return storage{}, err
	}
	return storage{dtype: dt, start: start, n: n / int64(dt.size)}, nil
}

// call returns what a call to a Python function or class makes, if it's one
// of those that this package knows.
func call(fn, args any) (any, error) {
	f, ok := fn.(global)
	a, isTuple := args.(tuple)
	if !ok || !isTuple {
		return nil, fmt.Errorf("calling a %T with a %T", fn, args)
	}
	switch f {
	case "collections OrderedDict":
		if len(a) != 0 {
			return nil, fmt.Errorf("OrderedDict has %d arguments, want none", len(a))
		}
		return dict{}, nil
	case "torch._utils _rebuild_tensor_v2":
		// (storage, offset, size, stride, requires_grad, hooks, [metadata])
		if len(a) < 4 {
			return nil, fmt.Errorf("a tensor has %d arguments", len(a))
		}
		s, ok1 := a[0].(storage)
		offset, ok2 := a[1].(int64)
		shape, ok3 := ints(a[2])
		strides, ok4 := ints(a[3])
		if !ok1 || !ok2 || !ok3 || !ok4 {
			return nil, fmt.Errorf("a tensor has arguments (%T, %T, %v, %v)", a[0], a[1], a[2], a[3])
		}
		return newTensor(s, offset, shape, strides)
	case "torch._utils _rebuild_parameter":
		// (data, requires_grad, hooks)
		if len(a) > 0 {
			if t, ok := a[0].(TensorInfo); ok {
				return t, nil
			}
		}
		return nil, errors.New("a parameter has no tensor")
	}
	return nil, fmt.Errorf("the file calls %s, which isn't supported", strconv.Quote(strings.Replace(string(f), " ", ".", 1)))
}

func ints(v any) ([]int, bool) {
	t, ok := v.(tuple)
	out := make([]int, len(t))
	for i, x := range t {
		n, isInt := x.(int64)
		ok = ok && isInt
		out[i] = int(n)
	}
	return out, ok
}

// newTensor returns the tensor that is a view of s, checking that it's all
// inside it.
func newTensor(s storage, offset int64, shape, strides []int) (TensorInfo, error) {
	bad := func(why string) (TensorInfo, error) {
		return TensorInfo{}, fmt.Errorf("a tensor with shape %v, strides %v and offset %d in a storage of %d elements %s", shape, strides, offset, s.n, why)
	}
	if len(shape) != len(strides) || offset < 0 || offset > s.n {
		return bad("is invalid")
	}
	empty := false
	for i, d := range shape {
		if d < 0 || strides[i] < 0 {
			return bad("is invalid")
		}
		empty = empty || d == 0
	}
	if !empty {
		// Bounding the element count, as well as the last element's
		// position, bounds the memory that reading the tensor takes.  It
		// only excludes tensors that repeat elements, from expand.
		n, last := int64(1), offset
		for i, d := range shape {
			if n > s.n/int64(d) {
				return bad("has more elements than that")
			}
			n *= int64(d)
			if d > 1 && int64(strides[i]) > (s.n-last)/int64(d-1) {
				return bad("goes past its end")
			}
			last += int64(d-1) * int64(strides[i])
		}
		if last >= s.n {
			return bad("goes past its end")
		}
	}
	return TensorInfo{
		DType:   s.dtype.name,
		Shape:   shape,
		strides: strides,
		start:   s.start + offset*int64(s.dtype.size),
	}, nil
}
