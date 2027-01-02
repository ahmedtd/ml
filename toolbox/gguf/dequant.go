package gguf

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/ahmedtd/ml/toolbox/array"
)

// dequantize decodes b, whole blocks of type t, into out.
func dequantize(t Type, b []byte, out []float32) error {
	values, bytes, ok := t.layout()
	if !ok {
		return fmt.Errorf("can't read %v", t)
	}
	if len(out)%values != 0 || len(b) != len(out)/values*bytes {
		return fmt.Errorf("%d bytes of %v don't hold %d values", len(b), t, len(out))
	}
	switch t {
	case F32:
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
		}
	case F16:
		for i := range out {
			out[i] = f16(b[2*i:])
		}
	case BF16:
		for i := range out {
			out[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
		}
	case Q8_0:
		array.DecodeQ8_0(out, b)
	case Q4_K:
		array.DecodeQ4_K(out, b)
	case Q5_K:
		array.DecodeQ5_K(out, b)
	case Q6_K:
		array.DecodeQ6_K(out, b)
	}
	return nil
}

// f16 decodes a little-endian IEEE half.
func f16(b []byte) float32 {
	h := binary.LittleEndian.Uint16(b)
	sign := uint32(h>>15) << 31
	exp := int(h>>10) & 0x1f
	man := uint32(h & 0x3ff)
	switch {
	case exp == 0x1f:
		return math.Float32frombits(sign | 0xff<<23 | man<<13)
	case exp == 0:
		v := float32(man) / (1 << 24)
		if sign != 0 {
			v = -v
		}
		return v
	}
	return math.Float32frombits(sign | uint32(exp+127-15)<<23 | man<<13)
}
