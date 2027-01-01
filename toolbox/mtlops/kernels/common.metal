// Included before every other file here: see catalog.go.  Its constants
// (TILE and so on) are defined there too, ahead of this.

#include <metal_stdlib>
using namespace metal;

// KERNEL makes a kernel, called name by the host, of a specialization of a
// kernel template.
#define KERNEL(name, ...) template [[host_name(name)]] [[kernel]] decltype(__VA_ARGS__) __VA_ARGS__;

// The formats of weights.  Each has load, which reads element j of a tensor
// of that format, w, as a float32, and the unblocked ones load4, which reads
// elements j to j + 3.

struct F32 {
	static float load(device const uchar* w, uint j) { return ((device const float*)w)[j]; }
	static float4 load4(device const uchar* w, uint j) {
		return float4(*(device const packed_float4*)((device const float*)w + j));
	}
};

struct F16 {
	static float load(device const uchar* w, uint j) { return ((device const half*)w)[j]; }
	static float4 load4(device const uchar* w, uint j) {
		return float4(half4(*(device const packed_half4*)((device const half*)w + j)));
	}
};

struct BF16 {
	static float load(device const uchar* w, uint j) { return ((device const bfloat*)w)[j]; }
	static float4 load4(device const uchar* w, uint j) {
		// A bfloat16 is the top half of a float32.
		const ushort4 u = ushort4(*(device const packed_ushort4*)((device const ushort*)w + j));
		return as_type<float4>(uint4(u) << 16);
	}
};

// f8 converts F8E4M3s to float32.  Shifted into place, an F8E4M3's exponent
// and mantissa are those of a half whose exponent bias is 8 more, so it's
// that half times 2^8.  That's exact for subnormals too (a large part of a
// typical fp8 checkpoint), without relying on float32 subnormals, which the
// GPU may flush.  NaN has to be mapped.
inline float4 f8(uchar4 b) {
	const ushort4 em = ushort4(b) & 0x7f;
	const ushort4 h = ((ushort4(b) & 0x80) << 8) | select(em << 7, ushort4(0x7e00), em == 0x7f);
	return float4(as_type<half4>(h)) * 256.0f;
}

inline float f8(uchar b) {
	const ushort em = b & 0x7f;
	const ushort h = ((b & 0x80) << 8) | (em == 0x7f ? 0x7e00 : em << 7);
	return float(as_type<half>(h)) * 256.0f;
}

struct F8 {
	static float load(device const uchar* w, uint j) { return f8(w[j]); }
	static float4 load4(device const uchar* w, uint j) { return f8(uchar4(*(device const packed_uchar4*)(w + j))); }
};

// The block-quantized formats hold their blocks as a GGUF file does.  Decoding
// a value on its own, as load does, reads its block's scales again for each;
// the kernels in gemv.metal decode several at once.

// Blocks of 32 values: a scale (float16), and 32 int8s.  See
// array.DecodeQ8_0.
struct Q8_0 {
	static float load(device const uchar* w, uint j) {
		device const uchar* b = w + (j >> 5) * 34;
		return float(*(device const half*)b) * float(char(b[2 + (j & 31)]));
	}
};

// Blocks of 256 values, in 8 sub-blocks of 32 with 6-bit scales and mins.
// See array.DecodeQ4_K.
struct Q4_K {
	static float load(device const uchar* w, uint j) {
		device const uchar* b = w + (j >> 8) * 144;
		const uint l = j & 255;
		// Each 32 bytes of nibbles hold two sub-blocks, s and s + 1, of 64
		// values: the low nibbles, then the high.
		const uint g = l >> 6, hi = (l >> 5) & 1, s = 2 * g + hi;
		uint sc, m;
		if (s < 4) {
			sc = b[4 + s] & 63;
			m = b[8 + s] & 63;
		} else {
			const uint lo = b[8 + s];
			sc = (lo & 0xf) | ((uint(b[s]) >> 6) << 4);
			m = (lo >> 4) | ((uint(b[4 + s]) >> 6) << 4);
		}
		const uint q = (uint(b[16 + 32 * g + (l & 31)]) >> (4 * hi)) & 0xf;
		device const half* d = (device const half*)b;
		return float(d[0]) * float(sc) * float(q) - float(d[1]) * float(m);
	}
};

// Blocks of 256 values, in halves of 128 whose 6-bit values are split into 4
// low bits and 2 high bits, with an int8 scale per 16 values.  See
// array.DecodeQ6_K.
struct Q6_K {
	static float load(device const uchar* w, uint j) {
		device const uchar* b = w + (j >> 8) * 210;
		const uint l = j & 255, h = l >> 7, quarter = (l >> 5) & 3, ll = l & 31;
		const uint lo = (uint(b[64 * h + 32 * (quarter & 1) + ll]) >> (4 * (quarter >> 1))) & 0xf;
		const uint hi = (uint(b[128 + 32 * h + ll]) >> (2 * quarter)) & 3;
		const float d = *(device const half*)(b + 208);
		return d * float(char(b[192 + 8 * h + 2 * quarter + (ll >> 4)])) * float(int(lo | (hi << 4)) - 32);
	}
};

// Blocks of 128 values: a scale (float32), and 128 F8E4M3s.  See
// array.DecodeF8B128.
struct F8B128 {
	static float load(device const uchar* w, uint j) {
		device const uchar* b = w + (j >> 7) * 132;
		return *(device const float*)b * f8(b[4 + (j & 127)]);
	}
};

// bf16 rounds v to bfloat16, to nearest even, giving its bits.
inline ushort bf16(float v) {
	const uint u = as_type<uint>(v);
	// Rounding could carry a NaN's bits out of its exponent.
	return (u & 0x7fffffff) > 0x7f800000 ? 0x7fc0 : ushort((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// barrier waits for the threadgroup, making its writes to threadgroup memory
// visible.
inline void barrier() { threadgroup_barrier(mem_flags::mem_threadgroup); }
