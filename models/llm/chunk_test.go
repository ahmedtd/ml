package llm

import "testing"

func TestPromptChunk(t *testing.T) {
	for _, tc := range []struct{ most, heads, keys, want int }{
		{256, 16, 0, 256},
		{256, 16, 32768, 256},
		{256, 16, 65536, 128},
		{256, 16, 262144, 32},
		{256, 32, 40960, 102},
		{4, 16, 262144, 4},
		{256, 64, 1 << 20, 16},
	} {
		if got := PromptChunk(tc.most, tc.heads, tc.keys); got != tc.want {
			t.Errorf("PromptChunk(%d, %d, %d) = %d, want %d", tc.most, tc.heads, tc.keys, got, tc.want)
		}
	}
}
