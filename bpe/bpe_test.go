package bpe

import (
	"testing"
	"unicode/utf8"

	"github.com/google/go-cmp/cmp"
)

var (
	text1       = "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace."
	wantTokens1 = []int{15496, 11, 466, 345, 588, 8887, 30, 220, 50256, 554, 262, 4252, 18250, 8812, 2114, 286, 617, 34680, 27271, 13}
)

func TestAgainstTiktoken(t *testing.T) {
	gpt2Merges := GPT2StringsToTokens()

	gotTokens := GPT2Tokenize(text1, []string{"<|endoftext|>"}, gpt2Merges)

	if diff := cmp.Diff(gotTokens, wantTokens1); diff != "" {
		t.Fatalf("Bad output; diff (-got +want)\n%s", diff)
	}
}

func FuzzGPT2Munge(f *testing.F) {
	f.Fuzz(func(t *testing.T, in int32) {
		if in < 0 {
			t.Skip("Skip negative number")
		}
		out := gpt2UnmungeRune(gpt2MungeRune(in))
		if diff := cmp.Diff(out, in); diff != "" {
			t.Fatalf("Didn't round-trip; diff (-got +want)\n%s", diff)
		}
	})
}

func FuzzBPE(f *testing.F) {
	gpt2Merges := GPT2StringsToTokens()
	f.Fuzz(func(t *testing.T, in string) {
		if !utf8.ValidString(in) {
			t.Skip("Not valid UTF-8")
		}

		gotTokens := GPT2Tokenize(in, []string{"<|endoftext|>"}, gpt2Merges)
		gotString := GPT2Untokenize(gotTokens, GPT2TokensToStrings())

		if diff := cmp.Diff(gotString, in); diff != "" {
			t.Fatalf("Didn't round-trip; diff (-got +want)\n%s", diff)
		}
	})
}
