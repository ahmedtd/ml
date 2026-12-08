package array

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"unsafe"
)

// Safetensors format: https://huggingface.co/docs/safetensors
//
//	[8 bytes: little-endian uint64 header length N]
//	[N bytes: JSON header]
//	[data section]
//
// The header maps each tensor name to its dtype, shape, and [begin, end) byte
// offsets relative to the start of the data section.  It may also contain a
// "__metadata__" entry mapping strings to strings.

// maxSafeTensorsHeaderLen is the header size limit from the safetensors spec.
const maxSafeTensorsHeaderLen = 100 << 20

// SafeTensorInfo describes one tensor in a safetensors header.
type SafeTensorInfo struct {
	DType       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets []int  `json:"data_offsets"`
}

// NumElements returns the number of elements implied by Shape.
func (info SafeTensorInfo) NumElements() int {
	n := 1
	for _, s := range info.Shape {
		n *= s
	}
	return n
}

// safeTensorDTypeSize gives the element size in bytes of each dtype that
// SafeTensorsFile can convert to float32.
var safeTensorDTypeSize = map[string]int{
	"F32":     4,
	"F16":     2,
	"BF16":    2,
	"F8_E4M3": 1,
}

// SafeTensorsFile is a safetensors file whose header has been parsed.  Tensor
// data is read on demand, so opening even a very large file is cheap.
type SafeTensorsFile struct {
	r         io.ReaderAt
	dataStart int64

	// Tensors maps each tensor name to its header entry.
	Tensors map[string]SafeTensorInfo

	// Metadata holds the optional "__metadata__" header entry.
	Metadata map[string]string
}

// OpenSafeTensors parses the header of the safetensors file in r and checks
// every entry for consistency.  It does not read any tensor data.
func OpenSafeTensors(r io.ReaderAt) (*SafeTensorsFile, error) {
	var lenBytes [8]byte
	if _, err := r.ReadAt(lenBytes[:], 0); err != nil {
		return nil, fmt.Errorf("while reading header length: %w", err)
	}
	headerLen := binary.LittleEndian.Uint64(lenBytes[:])
	if headerLen > maxSafeTensorsHeaderLen {
		return nil, fmt.Errorf("header length %d exceeds limit %d", headerLen, maxSafeTensorsHeaderLen)
	}

	headerBytes := make([]byte, headerLen)
	if _, err := r.ReadAt(headerBytes, 8); err != nil {
		return nil, fmt.Errorf("while reading header: %w", err)
	}

	raw := map[string]json.RawMessage{}
	if err := json.Unmarshal(headerBytes, &raw); err != nil {
		return nil, fmt.Errorf("while parsing header: %w", err)
	}

	f := &SafeTensorsFile{
		r:         r,
		dataStart: 8 + int64(headerLen),
		Tensors:   map[string]SafeTensorInfo{},
	}
	for name, msg := range raw {
		if name == "__metadata__" {
			if err := json.Unmarshal(msg, &f.Metadata); err != nil {
				return nil, fmt.Errorf("while parsing __metadata__: %w", err)
			}
			continue
		}

		var info SafeTensorInfo
		if err := json.Unmarshal(msg, &info); err != nil {
			return nil, fmt.Errorf("while parsing header entry %q: %w", name, err)
		}
		if err := checkSafeTensorInfo(info); err != nil {
			return nil, fmt.Errorf("header entry %q: %w", name, err)
		}
		f.Tensors[name] = info
	}

	return f, nil
}

func checkSafeTensorInfo(info SafeTensorInfo) error {
	if len(info.DataOffsets) != 2 {
		return fmt.Errorf("data_offsets %v must have 2 elements", info.DataOffsets)
	}
	begin, end := info.DataOffsets[0], info.DataOffsets[1]
	if begin < 0 || end < begin {
		return fmt.Errorf("bad data_offsets %v", info.DataOffsets)
	}
	for _, s := range info.Shape {
		if s < 0 {
			return fmt.Errorf("bad shape %v", info.Shape)
		}
	}
	// Only check the byte length for dtypes we know.  Unknown dtypes are
	// allowed in the header so that a file mixing in, say, integer tensors
	// can still be opened; reading them fails.
	if size, ok := safeTensorDTypeSize[info.DType]; ok {
		if want := info.NumElements() * size; end-begin != want {
			return fmt.Errorf("data_offsets %v span %d bytes, but %s%v needs %d", info.DataOffsets, end-begin, info.DType, info.Shape, want)
		}
	}
	return nil
}

// Names returns the names of all tensors in the file, sorted.
func (f *SafeTensorsFile) Names() []string {
	names := make([]string, 0, len(f.Tensors))
	for name := range f.Tensors {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// ReadBytes reads the raw little-endian bytes of the named tensor, in its
// stored dtype, into dst, which must be exactly the tensor's byte length.
func (f *SafeTensorsFile) ReadBytes(name string, dst []byte) error {
	info, ok := f.Tensors[name]
	if !ok {
		return fmt.Errorf("no tensor named %q", name)
	}
	begin, end := info.DataOffsets[0], info.DataOffsets[1]
	if len(dst) != end-begin {
		return fmt.Errorf("tensor %q is %d bytes, but dst is %d", name, end-begin, len(dst))
	}
	if len(dst) == 0 {
		return nil
	}
	if _, err := f.r.ReadAt(dst, f.dataStart+int64(begin)); err != nil {
		return fmt.Errorf("while reading tensor %q: %w", name, err)
	}
	return nil
}

// ReadF16 reads the named tensor, which must be stored as F16, as raw IEEE
// half-precision bits (for an F16 accelerator tensor; see
// toolbox.Accelerator.Alloc16).
func (f *SafeTensorsFile) ReadF16(name string) ([]uint16, error) {
	bits, dtype, err := f.Read16(name)
	if err == nil && dtype != "F16" {
		err = fmt.Errorf("tensor %q is %s, not F16", name, dtype)
	}
	return bits, err
}

// Read16 reads the named tensor, which must be stored in a 16-bit float
// format, F16 or BF16, as raw bits, and returns them with the format's
// safetensors name (for a 16-bit accelerator tensor; see
// toolbox.Accelerator.Alloc16).
func (f *SafeTensorsFile) Read16(name string) ([]uint16, string, error) {
	info, ok := f.Tensors[name]
	if !ok {
		return nil, "", fmt.Errorf("no tensor named %q", name)
	}
	if info.DType != "F16" && info.DType != "BF16" {
		return nil, "", fmt.Errorf("tensor %q is %s, not F16 or BF16", name, info.DType)
	}
	// As in ReadAF32, this assumes a little-endian host.
	bits := make([]uint16, info.NumElements())
	raw := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(bits))), 2*len(bits))
	if err := f.ReadBytes(name, raw); err != nil {
		return nil, "", err
	}
	return bits, info.DType, nil
}

// ReadAF32 reads the named tensor, converting F16, BF16 and F8_E4M3 to
// float32.
func (f *SafeTensorsFile) ReadAF32(name string) (*AF32, error) {
	info, ok := f.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("no tensor named %q", name)
	}

	n := info.NumElements()
	if n == 0 {
		return nil, fmt.Errorf("tensor %q has zero elements (shape %v), which AF32 cannot represent", name, info.Shape)
	}
	out := &AF32{
		V:     make([]float32, n),
		Shape: slices.Clone(info.Shape),
	}

	switch info.DType {
	case "F32":
		// Read straight into the output, viewed as bytes.  This assumes a
		// little-endian host, as does the rest of the toolbox.
		dst := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(out.V))), n*4)
		if err := f.ReadBytes(name, dst); err != nil {
			return nil, err
		}
	case "F16", "BF16":
		raw := make([]uint16, n)
		dst := unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(raw))), n*2)
		if err := f.ReadBytes(name, dst); err != nil {
			return nil, err
		}
		if info.DType == "F16" {
			F16ToF32(out.V, raw)
		} else {
			BF16ToF32(out.V, raw)
		}
	case "F8_E4M3":
		raw := make([]byte, n)
		if err := f.ReadBytes(name, raw); err != nil {
			return nil, err
		}
		F8E4M3ToF32(out.V, raw)
	default:
		return nil, fmt.Errorf("tensor %q has unsupported dtype %s", name, info.DType)
	}

	return out, nil
}

// ReadSafeTensors reads every tensor in a safetensors file, converting each to
// float32.  Prefer OpenSafeTensors for large files.
func ReadSafeTensors(r io.ReaderAt) (map[string]*AF32, error) {
	f, err := OpenSafeTensors(r)
	if err != nil {
		return nil, err
	}
	tensors := map[string]*AF32{}
	for _, name := range f.Names() {
		t, err := f.ReadAF32(name)
		if err != nil {
			return nil, err
		}
		tensors[name] = t
	}
	return tensors, nil
}

// WriteSafeTensors writes tensors to w in safetensors format, as F32.
func WriteSafeTensors(w io.Writer, tensors map[string]*AF32) error {
	keys := make([]string, 0, len(tensors))
	for k := range tensors {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	header := map[string]SafeTensorInfo{}
	dataOffset := 0
	for _, k := range keys {
		begin := dataOffset
		dataOffset += len(tensors[k].V) * 4
		header[k] = SafeTensorInfo{
			DType:       "F32",
			Shape:       tensors[k].Shape,
			DataOffsets: []int{begin, dataOffset},
		}
	}

	headerBytes, err := json.Marshal(header)
	if err != nil {
		return fmt.Errorf("while marshaling header: %w", err)
	}

	if err := binary.Write(w, binary.LittleEndian, uint64(len(headerBytes))); err != nil {
		return fmt.Errorf("while writing header length: %w", err)
	}
	if _, err := w.Write(headerBytes); err != nil {
		return fmt.Errorf("while writing header: %w", err)
	}
	for _, k := range keys {
		if err := binary.Write(w, binary.LittleEndian, tensors[k].V); err != nil {
			return fmt.Errorf("while writing %s values: %w", k, err)
		}
	}

	return nil
}

// f16Table maps every IEEE 754 binary16 bit pattern to its float32 value.
// At 256 KiB it is cheaper than bit manipulation per element and exact by
// construction.
var f16Table = func() *[1 << 16]float32 {
	var t [1 << 16]float32
	for h := range len(t) {
		t[h] = math.Float32frombits(f16BitsToF32Bits(uint16(h)))
	}
	return &t
}()

// f16BitsToF32Bits converts an IEEE 754 binary16 value to binary32, exactly.
// Every binary16 value, including subnormals, infinities, and NaN payloads,
// is representable in binary32.
func f16BitsToF32Bits(h uint16) uint32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h) & 0x3ff

	switch {
	case exp == 0x1f:
		// Inf or NaN: max exponent, keep the payload.
		return sign | 0xff<<23 | mant<<13
	case exp != 0:
		// Normal: rebias the exponent from 15 to 127.
		return sign | (exp+127-15)<<23 | mant<<13
	case mant == 0:
		// Signed zero.
		return sign
	default:
		// Subnormal binary16 becomes a normal binary32.  Shift the mantissa
		// up until its leading 1 reaches the implicit-bit position (bit 10),
		// lowering the exponent by one for each shift.
		e := uint32(127 - 15 + 1)
		for mant&0x400 == 0 {
			mant <<= 1
			e--
		}
		return sign | e<<23 | (mant&0x3ff)<<13
	}
}

// F16ToF32 converts IEEE 754 binary16 values in src to float32 in dst.
func F16ToF32(dst []float32, src []uint16) {
	if len(dst) != len(src) {
		panic(fmt.Sprintf("F16ToF32: len(dst) %d != len(src) %d", len(dst), len(src)))
	}
	t := f16Table
	for i, h := range src {
		dst[i] = t[h]
	}
}

// F32ToBF16 rounds src to bfloat16 values, to nearest even, into dst.
func F32ToBF16(dst []uint16, src []float32) {
	for i, v := range src {
		if v != v {
			dst[i] = 0x7fc0 // rounding could turn a NaN into an infinity or 0
			continue
		}
		u := math.Float32bits(v)
		dst[i] = uint16((u + 0x7fff + u>>16&1) >> 16)
	}
}

// BF16ToF32 converts bfloat16 values in src to float32 in dst.  bfloat16 is
// the top 16 bits of a float32, so this is exact.
func BF16ToF32(dst []float32, src []uint16) {
	if len(dst) != len(src) {
		panic(fmt.Sprintf("BF16ToF32: len(dst) %d != len(src) %d", len(dst), len(src)))
	}
	for i, b := range src {
		dst[i] = math.Float32frombits(uint32(b) << 16)
	}
}

// f8e4m3Table maps every F8_E4M3 bit pattern to its float32 value.
var f8e4m3Table = func() *[1 << 8]float32 {
	var t [1 << 8]float32
	for b := range len(t) {
		exp, mant := b>>3&0xf, float64(b&7)
		var v float64
		switch {
		case b&0x7f == 0x7f:
			v = math.NaN()
		case exp == 0:
			v = math.Ldexp(mant/8, -6)
		default:
			v = math.Ldexp(1+mant/8, exp-7)
		}
		if b&0x80 != 0 {
			v = math.Copysign(v, -1)
		}
		t[b] = float32(v)
	}
	return &t
}()

// F8E4M3ToF32 converts F8_E4M3 values (PyTorch's float8_e4m3fn) in src to
// float32 in dst, exactly.
func F8E4M3ToF32(dst []float32, src []uint8) {
	if len(dst) != len(src) {
		panic(fmt.Sprintf("F8E4M3ToF32: len(dst) %d != len(src) %d", len(dst), len(src)))
	}
	t := f8e4m3Table
	for i, b := range src {
		dst[i] = t[b]
	}
}
