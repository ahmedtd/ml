// The activations and their derivatives, selected by an act.Activation value.
// Keep in sync with package act.
//
// tanh and exp are computed via exp of a non-positive argument, so they
// can't overflow for large |x|.

inline float sigmoid(float x) {
	const float e = exp(-abs(x));
	return x >= 0 ? 1 / (1 + e) : e / (1 + e);
}

inline float stableTanh(float x) {
	const float e = exp(-2 * abs(x));
	return sign(x) * (1 - e) / (1 + e);
}

constant float geluC = 0.7978845608028654f;

// normalTail(x) is the probability that a standard normal variable is more than
// |x|, to a relative error of about 1e-6.  It's half of erfc(|x|/sqrt(2)), by
// the rational Chebyshev approximation in Numerical Recipes (erfcc).
inline float normalTail(float x) {
	const float z = min(abs(x), 13.0f) * 0.70710678f;
	const float t = 1 / (1 + 0.5f * z);
	const float p = -1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
		t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
	return 0.5f * t * exp(-z * z + p);
}

inline float actF(uint kind, float x) {
	switch (kind) {
	case 1: // GELUTanh
		return 0.5f * x * (1 + stableTanh(geluC * (x + 0.044715f * x * x * x)));
	case 2: // QuickGELU
		return x * sigmoid(1.702f * x);
	case 3: // SiLU
		return x * sigmoid(x);
	case 5: // Sigmoid
		return sigmoid(x);
	case 6: // Softplus
		return max(x, 0.0f) + log(1 + exp(-abs(x)));
	case 7: // SiTUGate
		return 4 * stableTanh(0.25f * x) * sigmoid(x);
	case 8: // SiTUValue
		return 25 * stableTanh(x / 25);
	case 9: // SignedSqrt
		return sign(x) * sqrt(max(abs(x), 1e-6f));
	case 10: // Sin
		return sin(x);
	case 11: // GELU
		return max(x, 0.0f) - abs(x) * normalTail(x);
	default: // Tanh
		return stableTanh(x);
	}
}

inline float actDF(uint kind, float x) {
	switch (kind) {
	case 1: { // GELUTanh
		const float t = stableTanh(geluC * (x + 0.044715f * x * x * x));
		return 0.5f * (1 + t) + 0.5f * x * (1 - t * t) * geluC * (1 + 3 * 0.044715f * x * x);
	}
	case 2: { // QuickGELU
		const float s = sigmoid(1.702f * x);
		return s + 1.702f * x * s * (1 - s);
	}
	case 3: { // SiLU
		const float s = sigmoid(x);
		return s * (1 + x * (1 - s));
	}
	case 5: { // Sigmoid
		const float s = sigmoid(x);
		return s * (1 - s);
	}
	case 6: // Softplus
		return sigmoid(x);
	case 7: { // SiTUGate
		const float t = stableTanh(0.25f * x), s = sigmoid(x);
		return (1 - t * t) * s + 4 * t * s * (1 - s);
	}
	case 8: { // SiTUValue
		const float t = stableTanh(x / 25);
		return 1 - t * t;
	}
	case 9: // SignedSqrt
		return abs(x) <= 1e-6f ? 0 : 0.5f / sqrt(abs(x));
	case 10: // Sin
		return cos(x);
	case 11: { // GELU
		const float q = normalTail(x);
		return (x > 0 ? 1 - q : q) + x * exp(-0.5f * x * x) * 0.39894228f;
	}
	default: { // Tanh
		const float t = stableTanh(x);
		return 1 - t * t;
	}
	}
}
