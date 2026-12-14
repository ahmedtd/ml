package array

import (
	"encoding/binary"
	"fmt"
	"math"
)

// GGML's block-quantized formats (see tensor.Q8_0, Q4_K and Q6_K), as
// llama.cpp's dequantize_row_* decode them.

// DecodeQ8_0 decodes Q8_0 blocks, 32 values each: a scale d (f16), then 32
// int8s, each value being d times its int8.
func DecodeQ8_0(dst []float32, src []byte) {
	checkBlocks("DecodeQ8_0", dst, src, 32, 34)
	for blk := range len(dst) / 32 {
		q := src[blk*34:]
		d := f16(q)
		for i := range 32 {
			dst[blk*32+i] = d * float32(int8(q[2+i]))
		}
	}
}

// DecodeQ4_K decodes Q4_K blocks, 256 values each: scales d and dmin (f16),
// 12 bytes of packed 6-bit scales and mins for eight sub-blocks of 32, then
// 128 bytes of nibbles.
func DecodeQ4_K(dst []float32, src []byte) {
	checkBlocks("DecodeQ4_K", dst, src, 256, 144)
	for blk := range len(dst) / 256 {
		b, out := src[blk*144:(blk+1)*144], dst[blk*256:(blk+1)*256]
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
}

func scaleMinK4(j int, q []byte) (uint8, uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return (q[j+4] & 0xf) | (q[j-4]>>6)<<4, (q[j+4] >> 4) | (q[j]>>6)<<4
}

// DecodeQ6_K decodes Q6_K blocks, 256 values each: 128 bytes of low
// nibbles, 64 of high pairs of bits, 16 int8 scales for sub-blocks of 16,
// then d (f16).
func DecodeQ6_K(dst []float32, src []byte) {
	checkBlocks("DecodeQ6_K", dst, src, 256, 210)
	for blk := range len(dst) / 256 {
		b := src[blk*210 : (blk+1)*210]
		d := f16(b[208:])
		for h := range 2 {
			ql := b[64*h : 64*h+64]
			qh := b[128+32*h : 128+32*h+32]
			sc := b[192+8*h : 192+8*h+8]
			o := dst[blk*256+128*h : blk*256+128*h+128]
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
}

func checkBlocks(fn string, dst []float32, src []byte, values, bytes int) {
	if len(dst)%values != 0 || len(src) != len(dst)/values*bytes {
		panic(fmt.Sprintf("%s: %d bytes don't hold %d values", fn, len(src), len(dst)))
	}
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
