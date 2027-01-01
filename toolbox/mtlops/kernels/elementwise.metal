// Kernels whose threads each compute some of the output's elements, on their
// own.  Their grids are capped (see elementwiseGrid), so thread i computes
// elements i, i + stride, and so on, where stride is the number of threads.

#define THREAD uint thread_ [[thread_position_in_grid]], uint stride_ [[threads_per_grid]]
#define EACH(i, n) for (uint i = thread_; i < (n); i += stride_)

// fill and copy_words are for transfer.go.

struct FillParams { uint n, value; };

[[host_name("fill")]] kernel void fill(device uint* dst [[buffer(0)]], constant FillParams& p [[buffer(1)]], THREAD) {
	EACH(i, p.n) dst[i] = p.value;
}

struct CopyWordsParams { uint n, srcOff, dstOff; };

[[host_name("copy_words")]] kernel void copyWords(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
		constant CopyWordsParams& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) dst[p.dstOff + i] = src[p.srcOff + i];
}

struct Params { uint n; };

[[host_name("add")]] kernel void add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
		device float* y [[buffer(2)]], constant Params& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) y[i] = a[i] + b[i];
}

[[host_name("add_into")]] kernel void addInto(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
		constant Params& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) dst[i] += src[i];
}

[[host_name("copy")]] kernel void copy(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
		constant Params& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) dst[i] = src[i];
}

[[host_name("relu")]] kernel void relu(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
		constant Params& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) y[i] = max(x[i], 0.0f);
}

[[host_name("relu_backprop")]] kernel void reluBackprop(device const float* x [[buffer(0)]],
		device const float* djdy [[buffer(1)]], device float* djdx [[buffer(2)]],
		constant Params& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) {
		if (x[i] > 0) djdx[i] += djdy[i];
	}
}

// The broadcast kernels repeat b, of nb elements, along the leading dimensions
// of a.

struct BroadcastParams { uint n, nb; };

[[host_name("add_broadcast")]] kernel void addBroadcast(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* y [[buffer(2)]],
		constant BroadcastParams& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) y[i] = a[i] + b[i % p.nb];
}

[[host_name("mul")]] kernel void mul(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
		device float* y [[buffer(2)]], constant BroadcastParams& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) y[i] = a[i] * b[i % p.nb];
}

[[host_name("mul_add_into")]] kernel void mulAddInto(device const float* a [[buffer(0)]],
		device const float* b [[buffer(1)]], device float* dst [[buffer(2)]],
		constant BroadcastParams& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) dst[i] += a[i] * b[i % p.nb];
}

struct ActivationParams { uint n, kind; };

[[host_name("activation")]] kernel void activation(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
		constant ActivationParams& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) y[i] = actF(p.kind, x[i]);
}

[[host_name("activation_backprop")]] kernel void activationBackprop(device const float* x [[buffer(0)]],
		device const float* djdy [[buffer(1)]], device float* djdx [[buffer(2)]],
		constant ActivationParams& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) djdx[i] += djdy[i] * actDF(p.kind, x[i]);
}

// adam is one Adam step; see toolbox.Accelerator.AdamUpdate.

struct AdamParams { uint n; float alphaT, beta1, beta2, epsilon; };

[[host_name("adam")]] kernel void adam(device const float* g [[buffer(0)]], device float* w [[buffer(1)]],
		device float* m [[buffer(2)]], device float* v [[buffer(3)]],
		constant AdamParams& p [[buffer(4)]], THREAD) {
	EACH(i, p.n) {
		const float mi = p.beta1 * m[i] + (1 - p.beta1) * g[i];
		const float vi = p.beta2 * v[i] + (1 - p.beta2) * g[i] * g[i];
		m[i] = mi;
		v[i] = vi;
		w[i] -= p.alphaT * mi / (sqrt(vi) + p.epsilon);
	}
}

// slice copies block-element runs, bigStride apart from startOff on, between a
// big tensor and a small one of n elements, the big one being y if into and x
// if not.

struct SliceParams { uint n, block, bigStride, startOff, into, accumulate; };

[[host_name("slice")]] kernel void slice(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
		constant SliceParams& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) {
		const uint o = i / p.block;
		const uint big = o * p.bigStride + p.startOff + (i - o * p.block);
		const uint from = p.into ? i : big, to = p.into ? big : i;
		y[to] = p.accumulate ? y[to] + x[from] : x[from];
	}
}

// permute permutes axes: it decomposes each output element's index by the
// output shape, and dots it with the input's strides, in the output's order of
// axes.

struct PermuteParams { uint n, rank, accumulate, pad, shape[8], stride[8]; };

[[host_name("permute")]] kernel void permute(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
		constant PermuteParams& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) {
		uint rest = i, from = 0;
		for (int d = int(p.rank) - 1; d >= 0; d--) {
			from += rest % p.shape[d] * p.stride[d];
			rest /= p.shape[d];
		}
		y[i] = p.accumulate ? y[i] + x[from] : x[from];
	}
}

// rope rotates the pairs of elements of x's heads, (..., T, heads, 2*rot), by
// the angles of their position's row of cos and sin, (T, rot).  n is the
// number of pairs.

struct RopeParams { uint n, rot, heads, T, inverse, accumulate; };

[[host_name("rope")]] kernel void rope(device const float* x [[buffer(0)]], device const float* cosT [[buffer(1)]],
		device const float* sinT [[buffer(2)]], device float* y [[buffer(3)]],
		constant RopeParams& p [[buffer(4)]], THREAD) {
	EACH(i, p.n) {
		const uint j = i % p.rot, t = i / p.rot / p.heads % p.T;
		const float c = cosT[t * p.rot + j];
		const float s = p.inverse ? -sinT[t * p.rot + j] : sinT[t * p.rot + j];
		const float x0 = x[2 * i], x1 = x[2 * i + 1];
		const float y0 = c * x0 - s * x1, y1 = s * x0 + c * x1;
		y[2 * i] = p.accumulate ? y[2 * i] + y0 : y0;
		y[2 * i + 1] = p.accumulate ? y[2 * i + 1] + y1 : y1;
	}
}

// validID reports whether the token ID id is an integer in [0, V).  The
// comparisons are false for NaN.
inline bool validID(float id, uint V) { return id >= 0 && id < float(V) && id == floor(id); }

// embedding looks up rows of the table w, (V, D): y[k, d] = w[ids[k], d], or 0
// for an invalid ID.  n is the size of y.

struct EmbeddingParams { uint n, V, D; };

template <typename W>
kernel void embedding(device const uchar* w [[buffer(0)]], device const float* ids [[buffer(1)]],
		device float* y [[buffer(2)]], constant EmbeddingParams& p [[buffer(3)]], THREAD) {
	EACH(i, p.n) {
		const float id = ids[i / p.D];
		y[i] = validID(id, p.V) ? W::load(w, uint(id) * p.D + i % p.D) : 0;
	}
}

KERNEL("embedding", embedding<F32>)
KERNEL("embedding_f16", embedding<F16>)
KERNEL("embedding_bf16", embedding<BF16>)
KERNEL("embedding_f8", embedding<F8>)
KERNEL("embedding_Q8_0", embedding<Q8_0>)
KERNEL("embedding_Q4_K", embedding<Q4_K>)
KERNEL("embedding_Q6_K", embedding<Q6_K>)
KERNEL("embedding_F8B128", embedding<F8B128>)

// embedding_djdw adds the gradients of N tokens into the table's gradient:
// djdw[ids[k], d] += djdy[k, d].  Tokens with the same ID add into the same
// row, so each thread owns columns d, and walks all of the tokens in order.
// That needs no synchronization, and is deterministic.

struct EmbeddingDjdwParams { uint N, D, V; };

[[host_name("embedding_djdw")]] kernel void embeddingDjdw(device const float* ids [[buffer(0)]],
		device const float* djdy [[buffer(1)]], device float* djdw [[buffer(2)]],
		constant EmbeddingDjdwParams& p [[buffer(3)]], THREAD) {
	EACH(d, p.D) {
		for (uint k = 0; k < p.N; k++) {
			const float id = ids[k];
			if (validID(id, p.V)) djdw[uint(id) * p.D + d] += djdy[k * p.D + d];
		}
	}
}

// to_bf16 rounds the size elements of w to bfloat16.  n is the number of words
// of y.

struct ToBF16Params { uint n, size; };

template <typename W>
kernel void toBF16(device const uchar* w [[buffer(0)]], device ushort* y [[buffer(1)]],
		constant ToBF16Params& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) {
		const uint j = 2 * i;
		y[j] = bf16(W::load(w, j));
		y[j + 1] = j + 1 < p.size ? bf16(W::load(w, j + 1)) : 0;
	}
}

KERNEL("f32_to_bf16", toBF16<F32>)
KERNEL("f16_to_bf16", toBF16<F16>)
KERNEL("f8_to_bf16", toBF16<F8>)
KERNEL("to_bf16_Q8_0", toBF16<Q8_0>)
KERNEL("to_bf16_Q4_K", toBF16<Q4_K>)
KERNEL("to_bf16_Q6_K", toBF16<Q6_K>)
KERNEL("to_bf16_F8B128", toBF16<F8B128>)

// to_f32 decodes w.

template <typename W>
kernel void toF32(device const uchar* w [[buffer(0)]], device float* y [[buffer(1)]],
		constant Params& p [[buffer(2)]], THREAD) {
	EACH(i, p.n) y[i] = W::load(w, i);
}

KERNEL("to_f32_F8B128", toF32<F8B128>)

// cross_entropy_grad computes the gradient of the mean sparse categorical
// cross-entropy loss with respect to the logits a, (B, C).  Each thread
// computes whole rows, since there are few classes.

struct CrossEntropyParams { uint B, C; };

[[host_name("cross_entropy_grad")]] kernel void crossEntropyGrad(device const float* y [[buffer(0)]],
		device const float* a [[buffer(1)]], device float* djda [[buffer(2)]],
		constant CrossEntropyParams& p [[buffer(3)]], THREAD) {
	EACH(k, p.B) {
		device const float* row = a + k * p.C;
		// For stability, use softmax(v) = softmax(v - max(v)).
		float m = row[0];
		for (uint i = 1; i < p.C; i++) m = max(m, row[i]);
		float sum = 0;
		for (uint i = 0; i < p.C; i++) sum += exp(row[i] - m);
		for (uint i = 0; i < p.C; i++) {
			// Clamp to match the host-side loss functions.
			float g = clamp(exp(row[i] - m) / sum, 1e-7f, 1 - 1e-7f);
			if (y[k] == float(i)) g -= 1;
			djda[k * p.C + i] = g / float(p.B);
		}
	}
}

// col_sum_accumulate adds the sums of the columns of X, (M, N), into y.  Each
// thread sums whole columns, so adjacent threads read adjacent addresses.  M
// should be small: see col_sum_partial.

struct ColSumParams { uint M, N; };

[[host_name("col_sum_accumulate")]] kernel void colSumAccumulate(device const float* X [[buffer(0)]],
		device float* y [[buffer(1)]], constant ColSumParams& p [[buffer(2)]], THREAD) {
	EACH(c, p.N) {
		float acc = 0;
		for (uint r = 0; r < p.M; r++) acc += X[r * p.N + c];
		y[c] += acc;
	}
}
