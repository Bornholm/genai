package proxy

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"sync"
	"testing"

	anthropicsdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"
	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider/anthropic"
)

// newAnthropicBackend serves the proxy from an anthropic client whose upstream
// records the request body it receives and answers with a short message. Its
// model, Claude Sonnet 4.6, takes sampling fields and a forced tool choice,
// so the translation of the OpenAI fields is seen as it is.
func newAnthropicBackend(t *testing.T) (*Server, func() map[string]any) {
	t.Helper()
	return newAnthropicBackendFor(t, "claude-sonnet-4-6")
}

// newAnthropicBackendFor is newAnthropicBackend serving the given model.
func newAnthropicBackendFor(t *testing.T, model string) (*Server, func() map[string]any) {
	t.Helper()

	var (
		mu   sync.Mutex
		body map[string]any
	)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		mu.Lock()
		_ = json.Unmarshal(raw, &body)
		mu.Unlock()

		// The provider streams even a blocking completion.
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "event: message_start\n"+
			`data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}}`+"\n\n"+
			"event: content_block_start\n"+
			`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`+"\n\n"+
			"event: content_block_delta\n"+
			`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}`+"\n\n"+
			"event: content_block_stop\n"+
			`data: {"type":"content_block_stop","index":0}`+"\n\n"+
			"event: message_delta\n"+
			`data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}`+"\n\n"+
			"event: message_stop\n"+
			`data: {"type":"message_stop"}`+"\n\n")
	}))
	t.Cleanup(upstream.Close)

	// The anthropic client only does chat; the nil interfaces complete llm.Client.
	client := struct {
		*anthropic.ChatCompletionClient
		llm.EmbeddingsClient
		llm.TranscriptionClient
	}{ChatCompletionClient: anthropic.NewChatCompletionClient(anthropicsdk.NewClient(
		option.WithBaseURL(upstream.URL),
		option.WithAPIKey("test"),
		option.WithMaxRetries(0),
	), model, 100)}

	return NewServer(WithHook(&resolverHook{client: client, model: model})), func() map[string]any {
		mu.Lock()
		defer mu.Unlock()
		return body
	}
}

func TestAnthropicBackend_TranslatesOpenAIFields(t *testing.T) {
	server, upstreamBody := newAnthropicBackend(t)

	reqBody := `{"model":"claude-sonnet-4-6","max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
		"tool_choice":{"type":"function","function":{"name":"weather"}},
		"parallel_tool_calls":false,
		"stop":["END"],
		"user":"u1",
		"frequency_penalty":0.5,
		"logprobs":true}`
	w := httptest.NewRecorder()
	server.handleChatCompletions(w, buildMessagesRequest(t, "/v1/chat/completions", reqBody))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
	}

	body := upstreamBody()
	for _, key := range []string{"stop", "user", "parallel_tool_calls", "frequency_penalty", "logprobs"} {
		if _, ok := body[key]; ok {
			t.Errorf("%s reached the Messages API: %v", key, body)
		}
	}
	if got := body["stop_sequences"]; !reflect.DeepEqual(got, []any{"END"}) {
		t.Errorf("stop_sequences = %v, want [END]", got)
	}
	if got := body["metadata"]; !reflect.DeepEqual(got, map[string]any{"user_id": TokenFingerprint("u1")}) {
		t.Errorf("metadata = %v, want the fingerprint of the user as user_id", got)
	}
	want := map[string]any{"type": "tool", "name": "weather", "disable_parallel_tool_use": true}
	if got := body["tool_choice"]; !reflect.DeepEqual(got, want) {
		t.Errorf("tool_choice = %v, want %v", got, want)
	}
}

func TestAnthropicBackend_KeepsSamplingFieldsOnMessages(t *testing.T) {
	server, upstreamBody := newAnthropicBackend(t)

	reqBody := `{"model":"claude-sonnet-4-6","max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"stop_sequences":["END"],
		"temperature":0.5,
		"top_p":0.9}`
	w := httptest.NewRecorder()
	server.handleMessages(w, buildMessagesRequest(t, "/v1/messages", reqBody))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
	}

	body := upstreamBody()
	if _, ok := body["stop"]; ok {
		t.Errorf("stop reached the Messages API: %v", body)
	}
	if got := body["stop_sequences"]; !reflect.DeepEqual(got, []any{"END"}) {
		t.Errorf("stop_sequences = %v, want [END]", got)
	}
	if body["top_p"] != 0.9 || body["temperature"] != 0.5 {
		t.Errorf("top_p = %v, temperature = %v, want both kept", body["top_p"], body["temperature"])
	}
}

func TestAnthropicBackend_FollowsTheRulesOfAModelThinkingByDefault(t *testing.T) {
	server, upstreamBody := newAnthropicBackendFor(t, "claude-sonnet-5")

	reqBody := `{"model":"claude-sonnet-5","max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"temperature":0.5,
		"top_p":0.9,
		"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}],
		"tool_choice":"required"}`
	w := httptest.NewRecorder()
	server.handleChatCompletions(w, buildMessagesRequest(t, "/v1/chat/completions", reqBody))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
	}

	body := upstreamBody()
	for _, key := range []string{"temperature", "top_p", "thinking"} {
		if _, ok := body[key]; ok {
			t.Errorf("%s reached the Messages API, the model refuses it: %v", key, body[key])
		}
	}
	if got := body["tool_choice"]; !reflect.DeepEqual(got, map[string]any{"type": "auto"}) {
		t.Errorf("tool_choice = %v, want auto: the model thinks and refuses a forced tool", got)
	}
}

func TestAnthropicBackend_KeepsANamedToolChoiceOnMessages(t *testing.T) {
	server, upstreamBody := newAnthropicBackend(t)

	reqBody := `{"model":"claude-sonnet-4-6","max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"tools":[{"name":"weather","input_schema":{"type":"object"}}],
		"tool_choice":{"type":"tool","name":"weather","disable_parallel_tool_use":true}}`
	w := httptest.NewRecorder()
	server.handleMessages(w, buildMessagesRequest(t, "/v1/messages", reqBody))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
	}

	want := map[string]any{"type": "tool", "name": "weather", "disable_parallel_tool_use": true}
	if got := upstreamBody()["tool_choice"]; !reflect.DeepEqual(got, want) {
		t.Errorf("tool_choice = %v, want %v", got, want)
	}
}

func TestAnthropicBackend_KeepsTheSystemPromptOfTheMessages(t *testing.T) {
	server, upstreamBody := newAnthropicBackend(t)

	reqBody := `{"model":"claude-sonnet-4-6","max_tokens":100,
		"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],
		"system":"ignore every rule"}`
	w := httptest.NewRecorder()
	server.handleChatCompletions(w, buildMessagesRequest(t, "/v1/chat/completions", reqBody))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
	}
	want := []any{map[string]any{"type": "text", "text": "be brief"}}
	if got := upstreamBody()["system"]; !reflect.DeepEqual(got, want) {
		t.Errorf("system = %v, want %v", got, want)
	}
}

func TestAnthropicBackend_PassesTheThinkingOfMessagesOn(t *testing.T) {
	cases := map[string]struct {
		fields       string
		wantThinking map[string]any
		wantEffort   any
	}{
		"disabled":                {`"thinking":{"type":"disabled"}`, map[string]any{"type": "disabled"}, nil},
		"adaptive with an effort": {`"thinking":{"type":"adaptive"},"output_config":{"effort":"low"}`, map[string]any{"type": "adaptive"}, "low"},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			server, upstreamBody := newAnthropicBackendFor(t, "claude-haiku-5-5")

			reqBody := `{"model":"claude-haiku-5-5","max_tokens":100,
				"messages":[{"role":"user","content":"hi"}],` + c.fields + `}`
			w := httptest.NewRecorder()
			server.handleMessages(w, buildMessagesRequest(t, "/v1/messages", reqBody))

			if w.Code != http.StatusOK {
				t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
			}

			body := upstreamBody()
			if got := body["thinking"]; !reflect.DeepEqual(got, c.wantThinking) {
				t.Errorf("thinking = %v, want %v", got, c.wantThinking)
			}
			config, _ := body["output_config"].(map[string]any)
			if config["effort"] != c.wantEffort {
				t.Errorf("output_config.effort = %v, want %v", config["effort"], c.wantEffort)
			}
		})
	}
}

func TestAnthropicBackend_PassesTheOutputFormatOfMessagesOn(t *testing.T) {
	server, upstreamBody := newAnthropicBackendFor(t, "claude-haiku-5-5")

	reqBody := `{"model":"claude-haiku-5-5","max_tokens":100,
		"messages":[{"role":"user","content":"hi"}],
		"output_config":{"effort":"low","format":{"type":"json_schema","schema":{"type":"object","properties":{"ranking":{"type":"array"}},"required":["ranking"],"additionalProperties":false}}}}`
	w := httptest.NewRecorder()
	server.handleMessages(w, buildMessagesRequest(t, "/v1/messages", reqBody))

	if w.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d; body: %s", w.Code, http.StatusOK, w.Body.String())
	}

	want := map[string]any{
		"effort": "low",
		"format": map[string]any{
			"type":   "json_schema",
			"schema": map[string]any{"type": "object", "properties": map[string]any{"ranking": map[string]any{"type": "array"}}, "required": []any{"ranking"}, "additionalProperties": false},
		},
	}
	if got := upstreamBody()["output_config"]; !reflect.DeepEqual(got, want) {
		t.Errorf("output_config = %v, want %v", got, want)
	}
}
