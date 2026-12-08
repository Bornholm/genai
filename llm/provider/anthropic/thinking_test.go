package anthropic

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/bornholm/genai/llm"
)

func TestModelTraitsOf(t *testing.T) {
	budget := modelTraits{style: thinkingBudget}
	adaptive46 := modelTraits{style: thinkingAdaptive}
	adaptive47 := modelTraits{style: thinkingAdaptive, refusesSampling: true, takesXHigh: true}
	adaptive5 := modelTraits{style: thinkingAdaptive, thinksByDefault: true, refusesSampling: true, takesXHigh: true}
	alwaysOn := modelTraits{style: thinkingAlwaysOn, thinksByDefault: true, refusesSampling: true, takesXHigh: true}

	cases := map[string]modelTraits{
		"claude-haiku-4-5":                   budget,
		"claude-sonnet-4-5-20250929":         budget,
		"claude-sonnet-4-20250514":           budget,
		"claude-opus-4-1":                    budget,
		"claude-3-7-sonnet-latest":           budget,
		"claude-sonnet-latest":               budget,
		"my-gateway-alias":                   budget,
		"claude-opus-4-6":                    adaptive46,
		"claude-sonnet-4-6":                  adaptive46,
		"claude-sonnet-4.6":                  adaptive46,
		"anthropic/claude-sonnet-4.5":        budget,
		"claude-opus-5.5":                    alwaysOn,
		"claude-opus-4-7":                    adaptive47,
		"claude-opus-4-8":                    adaptive47,
		"claude-sonnet-5":                    adaptive5,
		"claude-opus-5":                      adaptive5,
		"claude-haiku-5-5":                   adaptive5,
		"us.anthropic.claude-haiku-5-5-v1:0": adaptive5,
		"claude-sonnet-5-5":                  alwaysOn,
		"claude-opus-5-5":                    alwaysOn,
		"claude-fable-5":                     alwaysOn,
		"claude-fable-5-2":                   alwaysOn,
		"claude-mythos-5-1":                  alwaysOn,
		"claude-mythos-preview":              alwaysOn,
	}
	for model, want := range cases {
		if got := modelTraitsOf(model); got != want {
			t.Errorf("%s: got traits %+v, want %+v", model, got, want)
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

	t.Run("none disables thinking and keeps the temperature where sampling is allowed", func(t *testing.T) {
		body := marshalModelParams(t, "claude-sonnet-4-6", hi,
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

	t.Run("enabled false disables thinking", func(t *testing.T) {
		off := false
		body := marshalModelParams(t, "claude-opus-5", hi,
			llm.WithReasoning(&llm.ReasoningOptions{Enabled: &off}))
		thinking, _ := body["thinking"].(map[string]any)
		if thinking["type"] != "disabled" {
			t.Errorf("expected thinking disabled, got %v", body["thinking"])
		}
	})

	t.Run("enabled false on a model that cannot disable thinking is the lowest effort", func(t *testing.T) {
		off := false
		body := marshalModelParams(t, "claude-mythos-preview", hi,
			llm.WithReasoning(&llm.ReasoningOptions{Enabled: &off}))
		if _, present := body["thinking"]; present {
			t.Errorf("thinking must be left out, got %v", body["thinking"])
		}
		if effortOf(body) != "low" {
			t.Errorf("expected effort low, got %v", effortOf(body))
		}
	})

	t.Run("enabled true alone is adaptive thinking at the default effort", func(t *testing.T) {
		on := true
		body := marshalModelParams(t, "claude-sonnet-4-6", hi,
			llm.WithTemperature(0.2),
			llm.WithReasoning(&llm.ReasoningOptions{Enabled: &on}))
		thinking, _ := body["thinking"].(map[string]any)
		if thinking["type"] != "adaptive" {
			t.Errorf("expected adaptive thinking, got %v", body["thinking"])
		}
		if effortOf(body) != nil {
			t.Errorf("no effort must be sent, got %v", effortOf(body))
		}
		if _, present := body["temperature"]; present {
			t.Error("temperature must be dropped under thinking")
		}
	})

	t.Run("xhigh becomes high on a model that lacks it", func(t *testing.T) {
		for model, want := range map[string]string{
			"claude-sonnet-4-6": "high",
			"claude-opus-4-6":   "high",
			"claude-opus-4-7":   "xhigh",
			"claude-haiku-5-5":  "xhigh",
		} {
			body := marshalModelParams(t, model, hi,
				llm.WithReasoning(llm.NewReasoningOptions(llm.ReasoningEffortXHigh)))
			if effortOf(body) != want {
				t.Errorf("%s: expected effort %s, got %v", model, want, effortOf(body))
			}
		}
	})

	t.Run("a model refusing sampling never gets a temperature", func(t *testing.T) {
		for _, model := range []string{"claude-haiku-5-5", "claude-opus-4-7"} {
			body := marshalModelParams(t, model, hi,
				llm.WithTemperature(0.2),
				llm.WithReasoning(llm.NewReasoningOptions(llm.ReasoningEffortNone)))
			if _, present := body["temperature"]; present {
				t.Errorf("%s: temperature must be dropped, got %v", model, body["temperature"])
			}
		}
	})

	t.Run("a model refusing sampling drops forwarded sampling fields", func(t *testing.T) {
		body := marshalModelParams(t, "claude-opus-4-7", hi,
			llm.WithExtraFields(map[string]any{"temperature": 0.2, "top_p": 0.9, "top_k": 40}))
		for _, key := range []string{"temperature", "top_p", "top_k"} {
			if _, present := body[key]; present {
				t.Errorf("%s must be dropped, got %v", key, body[key])
			}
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

	t.Run("no reasoning options send nothing", func(t *testing.T) {
		body := marshalModelParams(t, "claude-opus-4-6", hi, llm.WithTemperature(0.2))
		if _, present := body["thinking"]; present {
			t.Errorf("thinking must be left out, got %v", body["thinking"])
		}
		if effortOf(body) != nil {
			t.Errorf("no effort must be sent, got %v", effortOf(body))
		}
		if body["temperature"] != 0.2 {
			t.Errorf("a model thinking only when asked keeps the temperature, got %v", body["temperature"])
		}
	})

	t.Run("no reasoning options on a model thinking by default", func(t *testing.T) {
		body := marshalModelParams(t, "claude-haiku-5-5", hi,
			llm.WithTemperature(0.2),
			llm.WithTools(weatherTool()),
			llm.WithToolChoice(llm.ToolChoiceRequired))
		if _, present := body["thinking"]; present {
			t.Errorf("thinking must be left out, got %v", body["thinking"])
		}
		if _, present := body["temperature"]; present {
			t.Errorf("temperature must be dropped, the model thinks, got %v", body["temperature"])
		}
		choice, _ := body["tool_choice"].(map[string]any)
		if choice["type"] != "auto" {
			t.Errorf("a forced tool choice must fall back to auto, got %v", body["tool_choice"])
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
