package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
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
		for blk := range len(out) / 32 {
			q := b[blk*34:]
			d := f16(q)
			for i := range 32 {
				out[blk*32+i] = d * float32(int8(q[2+i]))
			}
		}
	case Q4_K:
		for blk := range len(out) / 256 {
			decodeQ4K(b[blk*144:(blk+1)*144], out[blk*256:(blk+1)*256])
		}
	case Q6_K:
		for blk := range len(out) / 256 {
			decodeQ6K(b[blk*210:(blk+1)*210], out[blk*256:(blk+1)*256])
		}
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

// decodeQ4K decodes a Q4_K block: d and dmin (f16), 12 bytes of packed 6-bit
// scales and mins for eight sub-blocks of 32, then 128 bytes of nibbles.
func decodeQ4K(b []byte, out []float32) {
	d, dmin := f16(b), f16(b[2:])
	scales, qs := b[4:16], b[16:144]
	for j := range 4 {
		sc1, m1 := scaleMinK4(2*j, scales)
		sc2, m2 := scaleMinK4(2*j+1, scales)
		d1, min1 := d*float32(sc1), dmin*float32(m1)
		d2, min2 := d*float32(sc2), dmin*float32(m2)
		q := qs[32*j : 32*j+32]
		o := out[64*j : 64*j+64]
		for l := range 32 {
			o[l] = d1*float32(q[l]&0xf) - min1
			o[32+l] = d2*float32(q[l]>>4) - min2
		}
	}
}

func scaleMinK4(j int, q []byte) (uint8, uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return (q[j+4] & 0xf) | (q[j-4]>>6)<<4, (q[j+4] >> 4) | (q[j]>>6)<<4
}

// decodeQ6K decodes a Q6_K block: 128 bytes of low nibbles, 64 of high
// pairs of bits, 16 int8 scales for sub-blocks of 16, then d (f16).
func decodeQ6K(b []byte, out []float32) {
	d := f16(b[208:])
	for h := range 2 {
		ql := b[64*h : 64*h+64]
		qh := b[128+32*h : 128+32*h+32]
		sc := b[192+8*h : 192+8*h+8]
		o := out[128*h : 128*h+128]
		for l := range 32 {
			is := l / 16
			q1 := int(ql[l]&0xf|(qh[l]>>0&3)<<4) - 32
			q2 := int(ql[l+32]&0xf|(qh[l]>>2&3)<<4) - 32
			q3 := int(ql[l]>>4|(qh[l]>>4&3)<<4) - 32
			q4 := int(ql[l+32]>>4|(qh[l]>>6&3)<<4) - 32
			o[l] = d * float32(int8(sc[is])) * float32(q1)
			o[l+32] = d * float32(int8(sc[is+2])) * float32(q2)
			o[l+64] = d * float32(int8(sc[is+4])) * float32(q3)
			o[l+96] = d * float32(int8(sc[is+6])) * float32(q4)
		}
	}
}
