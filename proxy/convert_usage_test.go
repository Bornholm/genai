package proxy

import (
	"encoding/json"
	"testing"

	"github.com/bornholm/genai/llm"
)

// usageOf serialises v and returns its "usage" object.
func usageOf(t *testing.T, v any) map[string]any {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var body struct {
		Usage map[string]any `json:"usage"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if body.Usage == nil {
		t.Fatalf("no usage in %s", raw)
	}
	return body.Usage
}

// The prompt tokens served from the provider's cache reach the client as
// prompt_tokens_details.cached_tokens, as in the OpenAI API, on a full
// response and on the terminal chunk of a stream alike. prompt_tokens keeps
// including them.
func TestOpenAIUsageCarriesTheCachedPromptTokens(t *testing.T) {
	cached := llm.NewChatCompletionUsageWithCache(1000, 20, 1020, 960)
	cold := llm.NewChatCompletionUsage(1000, 20, 1020)
	message := llm.NewMessage(llm.RoleAssistant, "ok")

	for name, format := range map[string]func(llm.ChatCompletionUsage) any{
		"response": func(u llm.ChatCompletionUsage) any {
			return FormatChatCompletionResponse(llm.NewChatCompletionResponse(message, u), "m")
		},
		"stream": func(u llm.ChatCompletionUsage) any {
			return FormatStreamChunk(llm.NewCompleteStreamChunk(u), "id", "m", false)
		},
	} {
		t.Run(name, func(t *testing.T) {
			usage := usageOf(t, format(cached))
			if usage["prompt_tokens"] != float64(1000) {
				t.Errorf("prompt_tokens = %v, want 1000: it includes the cached tokens", usage["prompt_tokens"])
			}
			details, ok := usage["prompt_tokens_details"].(map[string]any)
			if !ok {
				t.Fatalf("no prompt_tokens_details in %v", usage)
			}
			if details["cached_tokens"] != float64(960) {
				t.Errorf("cached_tokens = %v, want 960", details["cached_tokens"])
			}

			// Without cached tokens the details are left out.
			if details, ok := usageOf(t, format(cold))["prompt_tokens_details"]; ok {
				t.Errorf("prompt_tokens_details = %v, want it absent", details)
			}

			// A client whose prompt tokens exclude the cache never reports
			// more cached tokens than prompt tokens.
			unfolded := llm.NewChatCompletionUsageWithCache(40, 20, 60, 960)
			details, ok = usageOf(t, format(unfolded))["prompt_tokens_details"].(map[string]any)
			if !ok || details["cached_tokens"] != float64(40) {
				t.Errorf("prompt_tokens_details = %v, want cached_tokens capped at 40", details)
			}
			// Capped to nothing, they are left out like no cached tokens.
			empty := llm.NewChatCompletionUsageWithCache(0, 20, 20, 960)
			if details, ok := usageOf(t, format(empty))["prompt_tokens_details"]; ok {
				t.Errorf("prompt_tokens_details = %v, want it absent", details)
			}
		})
	}
}
