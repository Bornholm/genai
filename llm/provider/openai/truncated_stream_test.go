package openai_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/bornholm/genai/llm/provider/openai"
)

func TestChatCompletionStream_DetectsTruncation(t *testing.T) {
	const partialTool = `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"search","arguments":"{\"q\":"}}]}}]}`
	const usage = `data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}`
	const finish = `data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`
	for _, tc := range []struct {
		name      string
		body      string
		truncated bool
		wantUsage bool
	}{
		{"cut text", contentChunk("Hel") + "\n\n", true, false},
		{"cut tool arguments", partialTool + "\n\n" + usage + "\n\n", true, true},
		{"finished without done", finish + "\n\n" + usage + "\n\n", false, true},
		{"done without finish reason", contentChunk("Hello") + "\n\ndata: [DONE]\n\n", false, false},
		{"cut marker", contentChunk("Hel") + "\n\ndata: [DON", true, false},
		{"unterminated finish event", contentChunk("Hel") + "\n\n" + finish, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = w.Write([]byte(tc.body))
			}))
			defer server.Close()

			ctx := context.Background()
			client, err := provider.Create(ctx, provider.WithChatCompletion(openai.Name, openai.Options{
				CommonOptions: provider.CommonOptions{BaseURL: server.URL, APIKey: "sk-test", Model: "gpt-test"},
			}))
			if err != nil {
				t.Fatal(err)
			}
			chunks, err := client.ChatCompletionStream(ctx, llm.WithMessages(llm.NewMessage(llm.RoleUser, "Hi")))
			if err != nil {
				t.Fatal(err)
			}

			var terminal llm.StreamChunk
			for chunk := range chunks {
				if terminal != nil {
					t.Fatal("received another chunk after the terminal chunk")
				}
				if chunk.Error() != nil || chunk.IsComplete() {
					terminal = chunk
				}
			}
			if terminal == nil {
				t.Fatal("missing terminal chunk")
			}
			if tc.truncated {
				var httpErr *llm.HTTPError
				if terminal.IsComplete() || !errors.As(terminal.Error(), &httpErr) || httpErr.StatusCode != http.StatusBadGateway {
					t.Fatalf("expected a truncation error, got complete=%t error=%v", terminal.IsComplete(), terminal.Error())
				}
			} else if !terminal.IsComplete() || terminal.Error() != nil {
				t.Fatalf("expected a completion, got %v", terminal.Error())
			}
			if tc.truncated && !tc.wantUsage && terminal.Usage() != nil {
				t.Fatalf("unexpected usage for a cut stream: %v", terminal.Usage())
			}
			if u := terminal.Usage(); tc.wantUsage && (u == nil || u.TotalTokens() != 4) {
				t.Fatalf("missing reported usage: %v", u)
			}
		})
	}
}
