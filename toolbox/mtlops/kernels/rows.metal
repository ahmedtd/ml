// Kernels over the last axis: threadgroup g computes rows g, g + groups, and
// so on, of n elements, whose threads each stride through the row, combining
// their results with Group's sum and max.

#define GROUP uint g_ [[threadgroup_position_in_grid]], uint groups_ [[threadgroups_per_grid]], \
	uint lid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]], \
	uint sg_ [[simdgroup_index_in_threadgroup]], uint sgs_ [[simdgroups_per_threadgroup]]
#define EACH_ROW(r) \
	threadgroup float red_[32]; \
	const Group group{red_, sg_, sgs_}; \
	for (uint r = g_; r < p.rows; r += groups_)
#define EACH(i, n) for (uint i = lid; i < (n); i += threads)

// EACH4 and EACH_REST loop over a row 4 elements at a time, from element i, and
// then over the rest of it.
#define EACH4(i, n) for (uint i = 4 * lid; i + 4 <= (n); i += 4 * threads)
#define EACH_REST(i, n) for (uint i = ((n) & ~3u) + lid; i < (n); i += threads)

inline float4 load4(device const float* x, uint i) { return float4(*(device const packed_float4*)(x + i)); }
inline void store4(device float* y, uint i, float4 v) { *(device packed_float4*)(y + i) = v; }

// Group combines values of each of the threadgroup's threads, which must all
// call its methods.  red has room for a value for each SIMD-group.
struct Group {
	threadgroup float* red;
	uint sg, sgs;

	float sum(float v) const {
		red[sg] = simd_sum(v);
		barrier();
		float s = 0;
		for (uint i = 0; i < sgs; i++) s += red[i];
		barrier();
		return s;
	}

	float max(float v) const {
		red[sg] = simd_max(v);
		barrier();
		float m = red[0];
		for (uint i = 1; i < sgs; i++) m = metal::max(m, red[i]);
		barrier();
		return m;
	}
};

struct Params { uint rows, n; float eps; uint center; };

// rowMax is the largest element of row x.
inline float rowMax(Group group, device const float* x, uint n, uint lid, uint threads) {
	float m = -FLT_MAX;
	EACH(i, n) m = max(m, x[i]);
	return group.max(m);
}

[[host_name("softmax")]] kernel void softmax(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]],
		constant Params& p [[buffer(2)]], GROUP) {
	EACH_ROW(r) {
		device const float* x = X + r * p.n;
		device float* y = Y + r * p.n;
		const float m = rowMax(group, x, p.n, lid, threads);
		float s = 0;
		EACH(i, p.n) {
			const float e = exp(x[i] - m);
			y[i] = e;
			s += e;
		}
		const float inv = 1 / group.sum(s);
		EACH(i, p.n) y[i] *= inv;
	}
}

// softmax_bf16 is softmax with y in bfloat16.  Each of y's rows starts on a
// multiple of 8 elements, as vkops's do.
[[host_name("softmax_bf16")]] kernel void softmaxBF16(device const float* X [[buffer(0)]],
		device ushort* Y [[buffer(1)]], constant Params& p [[buffer(2)]], GROUP) {
	EACH_ROW(r) {
		device const float* x = X + r * p.n;
		device ushort* y = Y + r * ((p.n + 7) / 8 * 8);
		const float m = rowMax(group, x, p.n, lid, threads);
		float s = 0;
		EACH(i, p.n) s += exp(x[i] - m);
		const float inv = 1 / group.sum(s);
		EACH(i, p.n) y[i] = bf16(exp(x[i] - m) * inv);
	}
}

[[host_name("softmax_backprop")]] kernel void softmaxBackprop(device const float* Y [[buffer(0)]],
		device const float* Djdy [[buffer(1)]], device float* Djdx [[buffer(2)]],
		constant Params& p [[buffer(3)]], GROUP) {
	EACH_ROW(r) {
		device const float* y = Y + r * p.n;
		device const float* djdy = Djdy + r * p.n;
		device float* djdx = Djdx + r * p.n;
		float d = 0;
		EACH(i, p.n) d += y[i] * djdy[i];
		d = group.sum(d);
		EACH(i, p.n) djdx[i] += y[i] * (djdy[i] - d);
	}
}

// Stats are a row's mean (0 unless centering) and the reciprocal of its
// standard deviation.
struct Stats { float mean, rstd; };

// rowStats makes two passes over the row (for the mean, then the squared
// deviations), which is more accurate than one of the sum and sum of squares.
inline Stats rowStats(Group group, device const float* x, constant Params& p, uint lid, uint threads) {
	float mean = 0;
	if (p.center) {
		float s = 0;
		EACH4(i, p.n) s += dot(load4(x, i), float4(1));
		EACH_REST(i, p.n) s += x[i];
		mean = group.sum(s) / float(p.n);
	}
	float sq = 0;
	EACH4(i, p.n) {
		const float4 v = load4(x, i) - mean;
		sq += dot(v, v);
	}
	EACH_REST(i, p.n) sq += (x[i] - mean) * (x[i] - mean);
	return {mean, rsqrt(group.sum(sq) / float(p.n) + p.eps)};
}

[[host_name("normalize")]] kernel void normalizeRows(device const float* X [[buffer(0)]],
		device float* Y [[buffer(1)]], constant Params& p [[buffer(2)]], GROUP) {
	EACH_ROW(r) {
		device const float* x = X + r * p.n;
		device float* y = Y + r * p.n;
		const Stats st = rowStats(group, x, p, lid, threads);
		EACH4(i, p.n) store4(y, i, (load4(x, i) - st.mean) * st.rstd);
		EACH_REST(i, p.n) y[i] = (x[i] - st.mean) * st.rstd;
	}
}

// normalize_mul is normalize, times w along the rows.
[[host_name("normalize_mul")]] kernel void normalizeMul(device const float* X [[buffer(0)]],
		device const float* w [[buffer(1)]], device float* Y [[buffer(2)]],
		constant Params& p [[buffer(3)]], GROUP) {
	EACH_ROW(r) {
		device const float* x = X + r * p.n;
		device float* y = Y + r * p.n;
		const Stats st = rowStats(group, x, p, lid, threads);
		EACH4(i, p.n) store4(y, i, (load4(x, i) - st.mean) * st.rstd * load4(w, i));
		EACH_REST(i, p.n) y[i] = (x[i] - st.mean) * st.rstd * w[i];
	}
}

[[host_name("normalize_backprop")]] kernel void normalizeBackprop(device const float* X [[buffer(0)]],
		device const float* Djdy [[buffer(1)]], device float* Djdx [[buffer(2)]],
		constant Params& p [[buffer(3)]], GROUP) {
	EACH_ROW(r) {
		device const float* x = X + r * p.n;
		device const float* djdy = Djdy + r * p.n;
		device float* djdx = Djdx + r * p.n;
		const Stats st = rowStats(group, x, p, lid, threads);
		float sg = 0, sgx = 0;
		EACH(i, p.n) {
			sg += djdy[i];
			sgx += djdy[i] * (x[i] - st.mean) * st.rstd;
		}
		const float mg = p.center ? group.sum(sg) / float(p.n) : 0;
		const float mgx = group.sum(sgx) / float(p.n);
		EACH(i, p.n) {
			const float xhat = (x[i] - st.mean) * st.rstd;
			djdx[i] += st.rstd * (djdy[i] - mg - xhat * mgx);
		}
	}
}
