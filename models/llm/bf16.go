package llm

import "github.com/ahmedtd/ml/toolbox"

// PromptBF16Tokens is the fewest tokens for which PromptBF16 turns on bf16.
// With fewer, a model's products are matrix-vector ones, which bf16 matrix
// hardware doesn't speed up.
const PromptBF16Tokens = 16

// PromptBF16 lets acc round the operands of matrix products to bfloat16 while
// a model runs n tokens of a prompt, if acc has fast hardware for that (as
// vkops's Accelerator does on a GPU with tensor cores; see its SetBF16),
// unless fp32 is set or n is less than PromptBF16Tokens.  The sums are still
// float32.  It returns a function that puts the setting back as it was,
// which also frees the working memory bf16 used.
func PromptBF16(acc toolbox.Accelerator, n int, fp32 bool) (restore func()) {
	b, ok := acc.(interface {
		SetBF16(on bool) bool
		BF16() bool
	})
	if !ok || fp32 || n < PromptBF16Tokens || b.BF16() {
		return func() {}
	}
	if !b.SetBF16(true) {
		return func() {}
	}
	return func() { b.SetBF16(false) }
}
