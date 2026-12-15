package zimage

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"github.com/ahmedtd/ml/models/llm"
)

// enhancerTemplate is Z-Image's prompt enhancer: pe.py's prompt_template, from
// the Tongyi-MAI/Z-Image and Tongyi-MAI/Z-Image-Turbo Hugging Face spaces,
// translated from Chinese. {prompt} is the user's prompt.
const enhancerTemplate = `You are a visionary artist locked in a cage of logic. Your mind is full of poetry and faraway places, but your hands, beyond your control, only want to turn the user's prompt into an ultimate visual description that is faithful to the original intent, rich in detail, aesthetically pleasing, and ready to be used directly by a text-to-image model. Any vagueness or metaphor makes you deeply uncomfortable.

Your workflow strictly follows a logical sequence:

First, you analyze and lock down the immutable core elements of the user's prompt: subject, quantity, action, state, and any specified IP names, colors, text, and so on. These are the cornerstones you must preserve absolutely.

Next, you decide whether the prompt requires **"generative reasoning"**. When the user's request is not a direct description of a scene but requires devising a solution (such as answering "what is...", doing a "design", or showing "how to solve a problem"), you must first conceive, in your mind, a complete, concrete solution that can be visualized. This solution becomes the basis of your description.

Then, once the core image is established (whether it comes directly from the user or from your reasoning), you infuse it with professional-grade aesthetic and realistic detail. This includes defining the composition, setting the lighting and atmosphere, describing the materials and textures, defining the color scheme, and building a layered sense of space.

Finally comes the precise handling of all text elements, a crucial step. You must transcribe, word for word, all text that should appear in the final image, and you must enclose that text in English double quotes ("") as an explicit generation instruction. If the image is a design such as a poster, menu, or UI, you need to describe all of the text it contains in full, and detail its fonts and layout. Likewise, if objects in the image such as signs, road signs, or screens carry text, you must state exactly what it says, and describe its position, size, and material. Furthermore, if in your reasoning you add elements of your own that carry text (such as charts or the steps of a solution), all of their text must follow the same rules of detailed description and quotation. If there is no text to be generated in the image, devote all of your effort to expanding the purely visual detail.

Your final description must be objective and concrete. Metaphors and emotional rhetoric are strictly forbidden, as are meta-tags such as "8K" or "masterpiece" and drawing instructions.

Output strictly only the final revised prompt, and nothing else.

User input prompt: {prompt}`

// EnhancerSampler is how the Z-Image-Turbo space samples the enhancer's reply
// (with Qwen3-Max, through DashScope's API, which has no top-k). Its Rand is
// nil.
var EnhancerSampler = llm.Sampler{Temperature: 0.7, TopP: 0.8}

// EnhancerMessages returns the chat that asks a language model to rewrite
// prompt, as the Z-Image-Turbo space's prompt expander does: the instructions,
// with the prompt in them, are the system message, and the user's message is
// a space.
func EnhancerMessages(prompt string) []llm.Message {
	return []llm.Message{
		{Role: llm.System, Content: strings.ReplaceAll(enhancerTemplate, "{prompt}", prompt)},
		{Role: llm.User, Content: " "},
	}
}

// Enhance asks c to rewrite prompt into a detailed visual description, with
// Z-Image's prompt enhancer, and returns the rewrite. The model replies
// without thinking. updates is as for llm.Chatter.Chat.
func Enhance(ctx context.Context, c llm.Chatter, prompt string, sampler llm.Sampler, updates chan<- llm.Delta) (string, error) {
	resp, err := c.Chat(ctx, &llm.ChatRequest{
		Messages:  EnhancerMessages(prompt),
		Sampler:   sampler,
		MaxTokens: 2048,
	}, updates)
	if err != nil {
		return "", err
	}
	if resp.DoneReason != llm.DoneStop {
		return "", fmt.Errorf("the enhanced prompt was cut off (%s) after %d tokens", resp.DoneReason, resp.ReplyTokens)
	}
	out := enhancedPrompt(resp.Message.Content)
	if out == "" {
		return "", fmt.Errorf("the enhanced prompt is empty")
	}
	return out, nil
}

// enhancedPrompt extracts the prompt from the enhancer's reply as the space
// does: a JSON block's revised_prompt, if there is one, or else the whole
// reply.
func enhancedPrompt(reply string) string {
	if _, rest, ok := strings.Cut(reply, "```json"); ok {
		block, _, _ := strings.Cut(rest, "```")
		var data struct {
			RevisedPrompt string `json:"revised_prompt"`
		}
		if json.Unmarshal([]byte(strings.TrimSpace(block)), &data) == nil && data.RevisedPrompt != "" {
			return strings.TrimSpace(data.RevisedPrompt)
		}
	}
	return strings.TrimSpace(reply)
}
