package llm

// maxScoreBytes bounds the memory of a chunk's attention scores, in float32, in
// PromptChunk.  A model makes a few tensors of that size.
const maxScoreBytes = 512 << 20

// PromptChunk returns how many tokens of a prompt to run through a model at
// once, at most most, so that a layer's attention scores, of heads query heads
// for each token over that many keys, don't take too much memory.  With a long
// context, that's fewer.
func PromptChunk(most, heads, keys int) int {
	// Few enough tokens are slow to run, so there are always some.
	return min(most, max(maxScoreBytes/(4*heads*max(keys, 1)), 16))
}
