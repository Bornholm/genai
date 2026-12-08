package anthropic

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"reflect"
	"slices"
	"strings"
	"testing"

	anthropicsdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/bornholm/genai/llm"
)

func weatherTool() llm.Tool {
	return llm.NewFuncTool("weather", "Get the weather", map[string]any{"type": "object"}, nil)
}

func TestBuildParams_ExtraFields_TranslatesOpenAIFields(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{
			"stop":              []any{"END", "STOP"},
			"user":              "u1",
			"top_p":             0.9,
			"frequency_penalty": 0.5,
			"presence_penalty":  0.5,
			"logprobs":          true,
			"store":             true,
			"metadata":          map[string]any{"team": "a"},
			"service_tier":      "flex",
		}),
	)

	if got := body["stop_sequences"]; !reflect.DeepEqual(got, []any{"END", "STOP"}) {
		t.Errorf("stop_sequences = %v, want [END STOP]", got)
	}
	if got := body["metadata"]; !reflect.DeepEqual(got, map[string]any{"user_id": "sha256:bb82030dbc2bcaba"}) {
		t.Errorf("metadata = %v, want the fingerprint of the user as user_id", got)
	}
	if got := body["top_p"]; got != 0.9 {
		t.Errorf("top_p = %v, want 0.9", got)
	}
	for _, key := range []string{"stop", "user", "frequency_penalty", "presence_penalty", "logprobs", "store", "service_tier"} {
		if _, ok := body[key]; ok {
			t.Errorf("%s reached the request body: %v", key, body)
		}
	}
}

func TestBuildParams_ExtraFields_StopAsAString(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"stop": "END"}),
	)
	if got := body["stop_sequences"]; !reflect.DeepEqual(got, []any{"END"}) {
		t.Errorf("stop_sequences = %v, want [END]", got)
	}
}

func TestBuildParams_ExtraFields_KeepsAnthropicValues(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{
			"metadata":     map[string]any{"user_id": "u2"},
			"user":         "u1",
			"service_tier": "standard_only",
		}),
	)
	if got := body["metadata"]; !reflect.DeepEqual(got, map[string]any{"user_id": "u2"}) {
		t.Errorf("metadata = %v, want the metadata user_id to win over user", got)
	}
	if got := body["service_tier"]; got != "standard_only" {
		t.Errorf("service_tier = %v, want standard_only", got)
	}
}

func TestBuildParams_ExtraFields_TopPFollowsTheSamplingRules(t *testing.T) {
	t.Run("with a temperature", func(t *testing.T) {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTemperature(0.5),
			llm.WithExtraFields(map[string]any{"top_p": 0.9}),
		)
		if body["top_p"] != 0.9 || body["temperature"] != 0.5 {
			t.Errorf("top_p = %v, temperature = %v, want both kept", body["top_p"], body["temperature"])
		}
	})

	t.Run("with thinking", func(t *testing.T) {
		budget := 2048
		enabled := true
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithMaxCompletionTokens(8192),
			llm.WithReasoning(&llm.ReasoningOptions{MaxTokens: &budget, Enabled: &enabled}),
			llm.WithExtraFields(map[string]any{"top_p": 0.9}),
		)
		if _, ok := body["top_p"]; ok {
			t.Errorf("top_p = %v, want it dropped under thinking", body["top_p"])
		}
	})
}

func TestBuildParams_ExtraFields_ToolChoiceNamingAFunction(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithTools(weatherTool()),
		llm.WithExtraFields(map[string]any{
			"tool_choice":         map[string]any{"type": "function", "function": map[string]any{"name": "weather"}},
			"parallel_tool_calls": false,
		}),
	)
	want := map[string]any{"type": "tool", "name": "weather", "disable_parallel_tool_use": true}
	if got := body["tool_choice"]; !reflect.DeepEqual(got, want) {
		t.Errorf("tool_choice = %v, want %v", got, want)
	}
	if _, ok := body["parallel_tool_calls"]; ok {
		t.Errorf("parallel_tool_calls reached the request body: %v", body)
	}
}

func TestBuildParams_ExtraFields_ParallelToolCalls(t *testing.T) {
	t.Run("on auto", func(t *testing.T) {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTools(weatherTool()),
			llm.WithToolChoice(llm.ToolChoiceAuto),
			llm.WithExtraFields(map[string]any{"parallel_tool_calls": false}),
		)
		want := map[string]any{"type": "auto", "disable_parallel_tool_use": true}
		if got := body["tool_choice"]; !reflect.DeepEqual(got, want) {
			t.Errorf("tool_choice = %v, want %v", got, want)
		}
	})

	t.Run("without tools", func(t *testing.T) {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithExtraFields(map[string]any{"parallel_tool_calls": false}),
		)
		if _, ok := body["tool_choice"]; ok {
			t.Errorf("tool_choice = %v, want none without tools", body["tool_choice"])
		}
		if _, ok := body["parallel_tool_calls"]; ok {
			t.Errorf("parallel_tool_calls reached the request body: %v", body)
		}
	})
}

func TestBuildParams_ExtraFields_ToolChoiceUnderThinking(t *testing.T) {
	budget := 2048
	enabled := true
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithMaxCompletionTokens(8192),
		llm.WithReasoning(&llm.ReasoningOptions{MaxTokens: &budget, Enabled: &enabled}),
		llm.WithTools(weatherTool()),
		llm.WithExtraFields(map[string]any{
			"tool_choice": map[string]any{"type": "function", "function": map[string]any{"name": "weather"}},
		}),
	)
	if got := body["tool_choice"]; !reflect.DeepEqual(got, map[string]any{"type": "auto"}) {
		t.Errorf("tool_choice = %v, want auto under thinking", got)
	}
}

func TestBuildParams_ExtraFields_MessagesToolChoice(t *testing.T) {
	for _, tc := range []struct {
		name   string
		choice map[string]any
		want   map[string]any
	}{
		{"none", map[string]any{"type": "none"}, map[string]any{"type": "none"}},
		{"auto", map[string]any{"type": "auto", "disable_parallel_tool_use": true},
			map[string]any{"type": "auto", "disable_parallel_tool_use": true}},
		{"any", map[string]any{"type": "any"}, map[string]any{"type": "any"}},
		{"tool", map[string]any{"type": "tool", "name": "weather"}, map[string]any{"type": "tool", "name": "weather"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := marshalParams(t,
				llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
				llm.WithTools(weatherTool()),
				llm.WithToolChoice(llm.ToolChoiceRequired),
				llm.WithExtraFields(map[string]any{"tool_choice": tc.choice}),
			)
			if got := body["tool_choice"]; !reflect.DeepEqual(got, tc.want) {
				t.Errorf("tool_choice = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestBuildParams_ExtraFields_ToolChoiceNamingAnUndeclaredTool(t *testing.T) {
	for _, choice := range []map[string]any{
		{"type": "function", "function": map[string]any{"name": "forecast"}},
		{"type": "tool", "name": "forecast"},
	} {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTools(weatherTool()),
			llm.WithToolChoice(llm.ToolChoiceRequired),
			llm.WithExtraFields(map[string]any{"tool_choice": choice}),
		)
		if got := body["tool_choice"]; !reflect.DeepEqual(got, map[string]any{"type": "any"}) {
			t.Errorf("tool_choice = %v for %v, want the typed choice kept", got, choice)
		}
	}
}

func TestBuildParams_ExtraFields_DropsMalformedValues(t *testing.T) {
	for _, tc := range []struct {
		key   string
		value any
		wire  string
	}{
		{"stop", []any{}, "stop_sequences"},
		{"stop", []any{"END", 1}, "stop_sequences"},
		{"stop", []any{""}, "stop_sequences"},
		{"stop", 42, "stop_sequences"},
		{"user", 42, "metadata"},
		{"metadata", map[string]any{"team": "a"}, "metadata"},
		{"top_p", "0.9", "top_p"},
		{"service_tier", "priority", "service_tier"},
		{"parallel_tool_calls", "no", "tool_choice"},
		{"tool_choice", map[string]any{"type": "allowed_tools"}, "tool_choice"},
	} {
		without := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTools(weatherTool()),
		)
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTools(weatherTool()),
			llm.WithExtraFields(map[string]any{tc.key: tc.value}),
		)
		if _, ok := body[tc.key]; ok && tc.key != tc.wire {
			t.Errorf("%s = %v reached the request body: %v", tc.key, tc.value, body)
		}
		if got, want := body[tc.wire], without[tc.wire]; !reflect.DeepEqual(got, want) {
			t.Errorf("%s = %v set %s = %v, want %v", tc.key, tc.value, tc.wire, got, want)
		}
	}
}

func TestBuildParams_ExtraFields_StopLeavesOutEmptyEntries(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"stop": []any{"END", ""}}),
	)
	if got := body["stop_sequences"]; !reflect.DeepEqual(got, []any{"END"}) {
		t.Errorf("stop_sequences = %v, want [END]", got)
	}
}

func TestBuildParams_ExtraFields_TopPAsAJSONNumber(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"top_p": json.Number("0.9")}),
	)
	if got := body["top_p"]; got != 0.9 {
		t.Errorf("top_p = %v, want 0.9", got)
	}
}

func TestBuildParams_ExtraFields_KeepsTheUserIDOfAnOpenAIMetadata(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"metadata": map[string]any{"user_id": "u2", "team": "a"}}),
	)
	if got := body["metadata"]; !reflect.DeepEqual(got, map[string]any{"user_id": "u2"}) {
		t.Errorf("metadata = %v, want only its user_id", got)
	}
}

func TestBuildParams_ExtraFields_TopK(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"top_k": 40}),
	)
	if got := body["top_k"]; got != float64(40) {
		t.Errorf("top_k = %v, want 40", got)
	}

	budget := 2048
	enabled := true
	body = marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithMaxCompletionTokens(8192),
		llm.WithReasoning(&llm.ReasoningOptions{MaxTokens: &budget, Enabled: &enabled}),
		llm.WithExtraFields(map[string]any{"top_k": 40}),
	)
	if _, ok := body["top_k"]; ok {
		t.Errorf("top_k = %v, want it dropped under thinking", body["top_k"])
	}
}

func TestBuildParams_ExtraFields_DropsFieldsTheProxyMaps(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{
			"max_completion_tokens": 10,
			"reasoning_effort":      "low",
			"response_format":       map[string]any{"type": "json_object"},
		}),
	)
	for _, key := range []string{"max_completion_tokens", "reasoning_effort", "response_format"} {
		if _, ok := body[key]; ok {
			t.Errorf("%s reached the request body: %v", key, body)
		}
	}
}

// droppedFields builds the request for the given extra fields and returns the
// fields the debug log reports dropped.
func droppedFields(t *testing.T, extra map[string]any, funcs ...llm.ChatCompletionOptionFunc) []string {
	t.Helper()
	return droppedModelFields(t, "claude-haiku-4-5", extra, funcs...)
}

// droppedModelFields is droppedFields for the given model.
func droppedModelFields(t *testing.T, model string, extra map[string]any, funcs ...llm.ChatCompletionOptionFunc) []string {
	t.Helper()
	var logs bytes.Buffer
	logger := slog.New(slog.NewJSONHandler(&logs, &slog.HandlerOptions{Level: slog.LevelDebug}))
	previous := slog.Default()
	slog.SetDefault(logger)
	defer slog.SetDefault(previous)

	funcs = append([]llm.ChatCompletionOptionFunc{llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi"))}, funcs...)
	funcs = append(funcs, llm.WithExtraFields(extra))
	if _, err := buildParams(context.Background(), llm.NewChatCompletionOptions(funcs...), model, DefaultMaxTokens); err != nil {
		t.Fatalf("could not build params: %+v", err)
	}

	for _, line := range strings.Split(strings.TrimSpace(logs.String()), "\n") {
		var entry struct {
			Msg    string   `json:"msg"`
			Fields []string `json:"fields"`
		}
		if json.Unmarshal([]byte(line), &entry) == nil && strings.HasPrefix(entry.Msg, "dropped request fields") {
			return entry.Fields
		}
	}
	return nil
}

func TestBuildParams_ExtraFields_LogsEveryDrop(t *testing.T) {
	for _, tc := range []struct {
		name  string
		extra map[string]any
		funcs []llm.ChatCompletionOptionFunc
		want  []string
	}{
		{"user behind a metadata user_id", map[string]any{"user": "u1", "metadata": map[string]any{"user_id": "u2"}}, nil, []string{"user"}},
		{"metadata user_id not a string", map[string]any{"metadata": map[string]any{"user_id": 123}}, nil, []string{"metadata.user_id"}},
		{"parallel_tool_calls without tools", map[string]any{"parallel_tool_calls": false}, nil, []string{"parallel_tool_calls"}},
		{"parallel_tool_calls with tools forbidden", map[string]any{"parallel_tool_calls": false},
			[]llm.ChatCompletionOptionFunc{llm.WithTools(weatherTool()), llm.WithToolChoice(llm.ToolChoiceNone)}, []string{"parallel_tool_calls"}},
		{"gateway fields", map[string]any{"reasoning": map[string]any{"effort": "high"}, "provider": map[string]any{}, "repetition_penalty": 1.1},
			nil, []string{"provider", "reasoning", "repetition_penalty"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := droppedFields(t, tc.extra, tc.funcs...); !reflect.DeepEqual(got, tc.want) {
				t.Errorf("dropped = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestBuildParams_ExtraFields_ForwardsOnlyMessagesAPIFields(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{
			"container":            "container_1",
			"include_reasoning":    true,
			"transforms":           []any{"middle-out"},
			"min_p":                0.1,
			"chat_template_kwargs": map[string]any{"enable_thinking": false},
		}),
	)
	if got := body["container"]; got != "container_1" {
		t.Errorf("container = %v, want it forwarded", got)
	}
	for _, key := range []string{"include_reasoning", "transforms", "min_p", "chat_template_kwargs"} {
		if _, ok := body[key]; ok {
			t.Errorf("%s reached the request body: %v", key, body)
		}
	}
}

func TestBuildParams_ExtraFields_TopKMustBeAWholeNumber(t *testing.T) {
	for _, value := range []any{"40", 40.5, -1} {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithExtraFields(map[string]any{"top_k": value}),
		)
		if _, ok := body["top_k"]; ok {
			t.Errorf("top_k = %v reached the request body as %v", value, body["top_k"])
		}
	}
}

func TestBuildParams_ExtraFields_CutsALongMetadataUserID(t *testing.T) {
	long := strings.Repeat("é", maxUserIDLength+10)
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"metadata": map[string]any{"user_id": long}}),
	)
	metadata, _ := body["metadata"].(map[string]any)
	if got, _ := metadata["user_id"].(string); got != strings.Repeat("é", maxUserIDLength) {
		t.Errorf("user_id has %d characters, want %d", len([]rune(got)), maxUserIDLength)
	}
}

func TestBuildParams_ExtraFields_ForwardedThinking(t *testing.T) {
	thinking := map[string]any{"type": "enabled", "budget_tokens": 2048}

	t.Run("drops what the API refuses with it", func(t *testing.T) {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithMaxCompletionTokens(8192),
			llm.WithTemperature(0.5),
			llm.WithTools(weatherTool()),
			llm.WithToolChoice(llm.ToolChoiceRequired),
			llm.WithExtraFields(map[string]any{"thinking": thinking, "top_p": 0.9, "top_k": 5}),
		)
		if !reflect.DeepEqual(body["thinking"], map[string]any{"type": "enabled", "budget_tokens": float64(2048)}) {
			t.Errorf("thinking = %v, want it forwarded", body["thinking"])
		}
		for _, key := range []string{"temperature", "top_p", "top_k"} {
			if _, ok := body[key]; ok {
				t.Errorf("%s = %v, want it dropped under a forwarded thinking", key, body[key])
			}
		}
		if got := body["tool_choice"]; !reflect.DeepEqual(got, map[string]any{"type": "auto"}) {
			t.Errorf("tool_choice = %v, want auto under a forwarded thinking", got)
		}
	})

	t.Run("adaptive", func(t *testing.T) {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTools(weatherTool()),
			llm.WithExtraFields(map[string]any{
				"thinking":            map[string]any{"type": "adaptive"},
				"temperature":         0.5,
				"tool_choice":         map[string]any{"type": "function", "function": map[string]any{"name": "weather"}},
				"parallel_tool_calls": false,
			}),
		)
		if _, ok := body["temperature"]; ok {
			t.Errorf("temperature = %v, want it dropped under a forwarded thinking", body["temperature"])
		}
		want := map[string]any{"type": "auto", "disable_parallel_tool_use": true}
		if got := body["tool_choice"]; !reflect.DeepEqual(got, want) {
			t.Errorf("tool_choice = %v, want %v", got, want)
		}
	})

	t.Run("disabled", func(t *testing.T) {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithExtraFields(map[string]any{"thinking": map[string]any{"type": "disabled"}, "top_p": 0.9, "temperature": 0.5}),
		)
		if body["top_p"] != 0.9 || body["temperature"] != 0.5 {
			t.Errorf("top_p = %v, temperature = %v, want both kept", body["top_p"], body["temperature"])
		}
	})
}

func TestBuildParams_ExtraFields_ForwardedDisabledThinkingOnAModelThatCannotTurnItOff(t *testing.T) {
	for _, model := range []string{"claude-mythos-preview", "claude-sonnet-5-5"} {
		body := marshalModelParams(t, model,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithTools(weatherTool()),
			llm.WithToolChoice(llm.ToolChoiceRequired),
			llm.WithExtraFields(map[string]any{"thinking": map[string]any{"type": "disabled"}, "temperature": 0.5}),
		)
		if _, ok := body["thinking"]; ok {
			t.Errorf("%s: thinking = %v, want it dropped, the model refuses disabled", model, body["thinking"])
		}
		if effortOf(body) != "low" {
			t.Errorf("%s: effort = %v, want low in place of disabled thinking", model, effortOf(body))
		}
		if _, ok := body["temperature"]; ok {
			t.Errorf("%s: temperature = %v, want it dropped, thinking stays on", model, body["temperature"])
		}
		if got := body["tool_choice"]; !reflect.DeepEqual(got, map[string]any{"type": "auto"}) {
			t.Errorf("%s: tool_choice = %v, want auto, thinking stays on", model, got)
		}
	}

	t.Run("is logged", func(t *testing.T) {
		dropped := droppedModelFields(t, "claude-opus-5-5", map[string]any{"thinking": map[string]any{"type": "disabled"}})
		if !reflect.DeepEqual(dropped, []string{"thinking"}) {
			t.Errorf("dropped = %v, want [thinking]", dropped)
		}
	})
}

func TestBuildParams_ExtraFields_ForwardedThinkingBudgetOnAnAdaptiveModel(t *testing.T) {
	extra := map[string]any{"thinking": map[string]any{"type": "enabled", "budget_tokens": 2048, "display": "omitted"}}
	for _, model := range []string{"claude-sonnet-4-6", "claude-haiku-5-5", "claude-opus-5-5"} {
		body := marshalModelParams(t, model, llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")), llm.WithExtraFields(extra))
		want := map[string]any{"type": "adaptive", "display": "omitted"}
		if got := body["thinking"]; !reflect.DeepEqual(got, want) {
			t.Errorf("%s: thinking = %v, want %v", model, got, want)
		}
	}

	t.Run("is logged", func(t *testing.T) {
		dropped := droppedModelFields(t, "claude-sonnet-4-6", extra)
		if !reflect.DeepEqual(dropped, []string{"thinking.budget_tokens"}) {
			t.Errorf("dropped = %v, want [thinking.budget_tokens]", dropped)
		}
	})

	t.Run("is kept on a model taking a budget", func(t *testing.T) {
		body := marshalModelParams(t, "claude-sonnet-4-5", llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")), llm.WithExtraFields(extra))
		thinking, _ := body["thinking"].(map[string]any)
		if thinking["type"] != "enabled" || thinking["budget_tokens"] != float64(2048) {
			t.Errorf("thinking = %v, want it forwarded as it is", body["thinking"])
		}
	})
}

func TestBuildParams_ExtraFields_LogsTheTemperatureAForwardedThinkingDrops(t *testing.T) {
	dropped := droppedFields(t, map[string]any{"thinking": map[string]any{"type": "adaptive"}}, llm.WithTemperature(0.5))
	if !reflect.DeepEqual(dropped, []string{"temperature"}) {
		t.Errorf("dropped = %v, want [temperature]", dropped)
	}
}

// translatedFields are the Messages API fields configureExtraFields sets from
// a value of its own, rather than forwarding them as they are.
var translatedFields = []string{"metadata", "service_tier", "temperature", "tool_choice", "top_k", "top_p"}

func TestMessagesAPIFields_CoversTheSDKParams(t *testing.T) {
	defined := map[string]struct{}{}
	for _, params := range []any{anthropicsdk.MessageNewParams{}, anthropicsdk.BetaMessageNewParams{}} {
		typ := reflect.TypeOf(params)
		for i := range typ.NumField() {
			name, _, _ := strings.Cut(typ.Field(i).Tag.Get("json"), ",")
			if name == "" || name == "-" {
				continue
			}
			defined[name] = struct{}{}
			if _, forwarded := messagesAPIFields[name]; forwarded || slices.Contains(translatedFields, name) {
				continue
			}
			t.Errorf("%s, a %s field, is neither forwarded nor translated: add it to messagesAPIFields", name, typ.Name())
		}
	}

	for name := range messagesAPIFields {
		if _, ok := defined[name]; !ok {
			t.Errorf("%s is forwarded but neither MessageNewParams nor BetaMessageNewParams defines it", name)
		}
		if slices.Contains(translatedFields, name) {
			t.Errorf("%s is both forwarded and translated", name)
		}
	}
}

func TestBuildParams_ExtraFields_Temperature(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithTemperature(0.2),
		llm.WithExtraFields(map[string]any{"temperature": 1.5}),
	)
	if body["temperature"] != 1.0 {
		t.Errorf("temperature = %v, want the forwarded one capped at 1", body["temperature"])
	}

	body = marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithTemperature(0.2),
		llm.WithExtraFields(map[string]any{"temperature": "hot"}),
	)
	if body["temperature"] != 0.2 {
		t.Errorf("temperature = %v, want the typed one kept over a malformed value", body["temperature"])
	}
}

func TestBuildParams_ExtraFields_LogsADropOnce(t *testing.T) {
	dropped := droppedFields(t, map[string]any{
		"thinking":    map[string]any{"type": "adaptive"},
		"temperature": 0.5,
	}, llm.WithTemperature(0.5))
	if !reflect.DeepEqual(dropped, []string{"temperature"}) {
		t.Errorf("dropped = %v, want [temperature]", dropped)
	}
}

func TestBuildParams_ExtraFields_DropsStream(t *testing.T) {
	body := marshalParams(t,
		llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
		llm.WithExtraFields(map[string]any{"stream": true}),
	)
	if _, ok := body["stream"]; ok {
		t.Errorf("stream = %v, want it dropped: the SDK call sets it", body["stream"])
	}
}

func TestBuildParams_ExtraFields_TopKOutOfRange(t *testing.T) {
	for _, value := range []any{1e30, json.Number("1e400")} {
		body := marshalParams(t,
			llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")),
			llm.WithExtraFields(map[string]any{"top_k": value}),
		)
		if _, ok := body["top_k"]; ok {
			t.Errorf("top_k = %v for %v, want it dropped", body["top_k"], value)
		}
	}
}
