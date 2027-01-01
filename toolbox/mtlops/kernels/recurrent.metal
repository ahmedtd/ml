// Recurrences over sequences.

// The gated delta rule, for one value head (threadgroup y) and
// DELTA_RULE_COLUMNS of its value features (threadgroup x), over all of the
// tokens in order.  Each thread keeps its column of the state S, (Dk, Dv), to
// itself, so the columns need no synchronization; only the token's key and
// query are shared.  With states, (Hv, Dk, Dv), the columns start from them,
// and are written back to them at the end; without, they start at 0.

struct DeltaRuleParams { uint T, Hk, Hv, Dk, Dv; };

#define DELTA_RULE_ARGS \
	device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]], \
	device const float* g [[buffer(3)]], device const float* beta [[buffer(4)]], device float* y [[buffer(5)]], \
	uint2 tg [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]]

template <bool State>
inline void deltaRuleRun(device const float* q, device const float* k, device const float* v, device const float* g,
		device const float* beta, device float* y, device float* states, constant DeltaRuleParams& p,
		uint2 tg, uint lid, threadgroup float* kt, threadgroup float* qt) {
	const uint h = tg.y, kh = h / (p.Hv / p.Hk), j = tg.x * DELTA_RULE_COLUMNS + lid;
	float s[DELTA_RULE_MAX_DK];
	for (uint i = 0; i < p.Dk; i++) s[i] = State && j < p.Dv ? states[(h * p.Dk + i) * p.Dv + j] : 0;
	for (uint t = 0; t < p.T; t++) {
		barrier();
		for (uint i = lid; i < p.Dk; i += DELTA_RULE_COLUMNS) {
			kt[i] = k[(t * p.Hk + kh) * p.Dk + i];
			qt[i] = q[(t * p.Hk + kh) * p.Dk + i];
		}
		barrier();
		if (j < p.Dv) {
			const uint th = t * p.Hv + h;
			const float decay = exp(g[th]);
			float mem = 0;
			for (uint i = 0; i < p.Dk; i++) {
				s[i] *= decay;
				mem += s[i] * kt[i];
			}
			const float delta = beta[th] * (v[th * p.Dv + j] - mem);
			float out = 0;
			for (uint i = 0; i < p.Dk; i++) {
				s[i] += kt[i] * delta;
				out += s[i] * qt[i];
			}
			y[th * p.Dv + j] = out;
		}
	}
	if (State && j < p.Dv) {
		for (uint i = 0; i < p.Dk; i++) states[(h * p.Dk + i) * p.Dv + j] = s[i];
	}
}

[[host_name("delta_rule")]] kernel void deltaRule(DELTA_RULE_ARGS, constant DeltaRuleParams& p [[buffer(6)]]) {
	threadgroup float kt[DELTA_RULE_MAX_DK], qt[DELTA_RULE_MAX_DK];
	deltaRuleRun<false>(q, k, v, g, beta, y, nullptr, p, tg, lid, kt, qt);
}

[[host_name("delta_rule_state")]] kernel void deltaRuleState(DELTA_RULE_ARGS, device float* states [[buffer(6)]],
		constant DeltaRuleParams& p [[buffer(7)]]) {
	threadgroup float kt[DELTA_RULE_MAX_DK], qt[DELTA_RULE_MAX_DK];
	deltaRuleRun<true>(q, k, v, g, beta, y, states, p, tg, lid, kt, qt);
}

// lstm runs an LSTM's recurrence over whole sequences: threadgroup g takes
// sequences g, g + groups, and so on.  The threads share the hidden state, and
// each computes every 256th unit of it, keeping those units' cell states to
// itself.

struct LSTMParams { uint N, T, H, reverse; };

[[host_name("lstm")]] kernel void lstm(device const float* z [[buffer(0)]], device const float* w [[buffer(1)]],
		device float* y [[buffer(2)]], constant LSTMParams& p [[buffer(3)]],
		uint group [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
		uint lid [[thread_index_in_threadgroup]]) {
	constexpr uint units = LSTM_MAX_HIDDEN / 256;
	threadgroup float h[LSTM_MAX_HIDDEN];
	const uint H = p.H;
	float c[units], next[units];
	for (uint n = group; n < p.N; n += groups) {
		barrier();
		for (uint u = 0; u < units; u++) {
			c[u] = 0;
			h[u * 256 + lid] = 0;
		}
		for (uint s = 0; s < p.T; s++) {
			const uint row = n * p.T + (p.reverse ? p.T - 1 - s : s);
			barrier();
			for (uint u = 0; u * 256 + lid < H; u++) {
				const uint j = u * 256 + lid;
				device const float* zs = z + row * 4 * H + j;
				device const float* ws = w + j * H;
				// The input, forget, cell and output gates.
				float4 gates = float4(zs[0], zs[H], zs[2 * H], zs[3 * H]);
				for (uint i = 0; i < H; i++) {
					gates += h[i] * float4(ws[i], ws[H * H + i], ws[2 * H * H + i], ws[3 * H * H + i]);
				}
				c[u] = sigmoid(gates.y) * c[u] + sigmoid(gates.x) * stableTanh(gates.z);
				next[u] = sigmoid(gates.w) * stableTanh(c[u]);
			}
			barrier();
			for (uint u = 0; u * 256 + lid < H; u++) {
				const uint j = u * 256 + lid;
				h[j] = next[u];
				y[row * H + j] = next[u];
			}
		}
	}
}
