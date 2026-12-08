package anthropic

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/bornholm/genai/llm"
)

func TestThinkingStyleOf(t *testing.T) {
	cases := map[string]thinkingStyle{
		"claude-haiku-4-5":                   thinkingBudget,
		"claude-sonnet-4-5-20250929":         thinkingBudget,
		"claude-sonnet-4-20250514":           thinkingBudget,
		"claude-opus-4-1":                    thinkingBudget,
		"claude-3-7-sonnet-latest":           thinkingBudget,
		"my-gateway-alias":                   thinkingBudget,
		"claude-opus-4-6":                    thinkingAdaptive,
		"claude-sonnet-4-6":                  thinkingAdaptive,
		"claude-opus-4-8":                    thinkingAdaptive,
		"claude-sonnet-5":                    thinkingAdaptive,
		"claude-opus-5":                      thinkingAdaptive,
		"claude-haiku-5-5":                   thinkingAdaptive,
		"us.anthropic.claude-haiku-5-5-v1:0": thinkingAdaptive,
		"claude-sonnet-5-5":                  thinkingAlwaysOn,
		"claude-opus-5-5":                    thinkingAlwaysOn,
		"claude-fable-5":                     thinkingAlwaysOn,
		"claude-fable-5-2":                   thinkingAlwaysOn,
	}
	for model, want := range cases {
		if got := thinkingStyleOf(model); got != want {
			t.Errorf("%s: got style %d, want %d", model, got, want)
		}
	}
}

// marshalModelParams builds the request for the given model and decodes
// the wire JSON.
func marshalModelParams(t *testing.T, model string, funcs ...llm.ChatCompletionOptionFunc) map[string]any {
	t.Helper()
	params, err := buildParams(context.Background(), llm.NewChatCompletionOptions(funcs...), model, DefaultMaxTokens)
	if err != nil {
		t.Fatalf("could not build params: %+v", err)
	}
	raw, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("could not marshal params: %v", err)
	}
	var body map[string]any
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatalf("could not decode params: %v", err)
	}
	return body
}

func effortOf(body map[string]any) any {
	config, _ := body["output_config"].(map[string]any)
	return config["effort"]
}

func TestBuildParams_AdaptiveThinking(t *testing.T) {
	hi := llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi"))

	t.Run("effort maps to output_config.effort, never to a budget", func(t *testing.T) {
		body := marshalModelParams(t, "claude-haiku-5-5", hi,
			llm.WithReasoning(llm.NewReasoningOptions(llm.ReasoningEffortMinimal)))
		thinking, _ := body["thinking"].(map[string]any)
		if thinking["type"] != "adaptive" || thinking["budget_tokens"] != nil {
			t.Errorf("unexpected thinking config: %v", body["thinking"])
		}
		if effortOf(body) != "low" {
			t.Errorf("minimal must become effort low, got %v", effortOf(body))
		}
		if body["max_tokens"] != float64(DefaultMaxTokens) {
			t.Errorf("max_tokens must stay the default, got %v", body["max_tokens"])
		}
	})

	t.Run("none disables thinking and keeps the temperature", func(t *testing.T) {
		body := marshalModelParams(t, "claude-haiku-5-5", hi,
			llm.WithTemperature(0.2),
			llm.WithReasoning(llm.NewReasoningOptions(llm.ReasoningEffortNone)))
		thinking, _ := body["thinking"].(map[string]any)
		if thinking["type"] != "disabled" {
			t.Errorf("expected thinking disabled, got %v", body["thinking"])
		}
		if effortOf(body) != nil {
			t.Errorf("no effort must be sent beside disabled thinking, got %v", effortOf(body))
		}
		if body["temperature"] != 0.2 {
			t.Errorf("temperature must be kept when thinking is off, got %v", body["temperature"])
		}
	})

	t.Run("none on a model that cannot disable thinking is the lowest effort", func(t *testing.T) {
		for _, model := range []string{"claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2"} {
			body := marshalModelParams(t, model, hi,
				llm.WithTemperature(0.2),
				llm.WithReasoning(llm.NewReasoningOptions(llm.ReasoningEffortNone)))
			if _, present := body["thinking"]; present {
				t.Errorf("%s: thinking must be left out, got %v", model, body["thinking"])
			}
			if effortOf(body) != "low" {
				t.Errorf("%s: expected effort low, got %v", model, effortOf(body))
			}
			if _, present := body["temperature"]; present {
				t.Errorf("%s: temperature must be dropped, thinking stays on", model)
			}
		}
	})

	t.Run("no reasoning options leave the model default", func(t *testing.T) {
		body := marshalModelParams(t, "claude-haiku-5-5", hi, llm.WithTemperature(0.2))
		if _, present := body["thinking"]; present {
			t.Errorf("thinking must be left out, got %v", body["thinking"])
		}
		if effortOf(body) != nil {
			t.Errorf("no effort must be sent, got %v", effortOf(body))
		}
		if body["temperature"] != 0.2 {
			t.Errorf("the caller's temperature must be kept, got %v", body["temperature"])
		}
	})

	t.Run("explicit budget becomes adaptive thinking", func(t *testing.T) {
		budget := 6000
		body := marshalModelParams(t, "claude-opus-5", hi,
			llm.WithReasoning(&llm.ReasoningOptions{MaxTokens: &budget}))
		thinking, _ := body["thinking"].(map[string]any)
		if thinking["type"] != "adaptive" || thinking["budget_tokens"] != nil {
			t.Errorf("unexpected thinking config: %v", body["thinking"])
		}
	})

	t.Run("structured output and effort share output_config", func(t *testing.T) {
		schema := llm.NewResponseSchema("ranking", "A ranking", map[string]any{
			"type":                 "object",
			"properties":           map[string]any{"ranking": map[string]any{"type": "array", "items": map[string]any{"type": "integer"}}},
			"required":             []string{"ranking"},
			"additionalProperties": false,
		})
		body := marshalModelParams(t, "claude-haiku-5-5", hi,
			llm.WithJSONResponse(schema),
			llm.WithReasoning(llm.NewReasoningOptions(llm.ReasoningEffortHigh)))
		config, _ := body["output_config"].(map[string]any)
		if config["effort"] != "high" || config["format"] == nil {
			t.Errorf("expected both effort and format, got %v", body["output_config"])
		}
	})
}
