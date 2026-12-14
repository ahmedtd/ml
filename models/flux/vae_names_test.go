package flux

import "testing"

func TestBFLName(t *testing.T) {
	for diffusers, want := range map[string]string{
		"conv_in.weight":                             "conv_in.weight",
		"conv_norm_out.bias":                         "norm_out.bias",
		"conv_out.weight":                            "conv_out.weight",
		"mid_block.resnets.0.norm1.weight":           "mid.block_1.norm1.weight",
		"mid_block.resnets.1.conv2.bias":             "mid.block_2.conv2.bias",
		"mid_block.attentions.0.group_norm.weight":   "mid.attn_1.norm.weight",
		"mid_block.attentions.0.to_q.weight":         "mid.attn_1.q.weight",
		"mid_block.attentions.0.to_out.0.bias":       "mid.attn_1.proj_out.bias",
		"up_blocks.0.resnets.2.conv1.weight":         "up.3.block.2.conv1.weight",
		"up_blocks.0.upsamplers.0.conv.weight":       "up.3.upsample.conv.weight",
		"up_blocks.3.resnets.0.conv_shortcut.weight": "up.0.block.0.nin_shortcut.weight",
		"up.2.block.1.nin_shortcut.weight":           "up.2.block.1.nin_shortcut.weight", // BFL's
		"mid.attn_1.proj_out.weight":                 "mid.attn_1.proj_out.weight",
	} {
		if got, ok := bflName(diffusers, 4); !ok || got != want {
			t.Errorf("bflName(%q) = %q, %v; want %q", diffusers, got, ok, want)
		}
	}
	for _, bad := range []string{"up_blocks.4.resnets.0.conv1.weight", "mid_block.resnets.2.conv1.weight", "up_blocks.0.attentions.0.to_q.weight"} {
		if got, ok := bflName(bad, 4); ok {
			t.Errorf("bflName(%q) = %q, want an error", bad, got)
		}
	}
}
