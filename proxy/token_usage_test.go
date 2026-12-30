package proxy

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/bornholm/genai/llm"
)

// The counters and the cost only some providers report reach the hooks on a
// full response as on a stream: a proxy bills cache writes at another rate.
func TestFullResponsesReportTheOptionalUsageToTheHooks(t *testing.T) {
	const body = `{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`

	for _, path := range []string{"/chat/completions", "/messages"} {
		t.Run(path, func(t *testing.T) {
			cost := 0.25
			usage := llm.NewChatCompletionUsageFull(1000, 20, 1020, 600, 300, &cost, "USD")
			client := &mockChatClient{response: llm.NewChatCompletionResponse(llm.NewMessage(llm.RoleAssistant, "Hello!"), usage)}
			recorder := &usageRecorder{}
			server := NewServer(WithHook(&resolverHook{client: client, model: "m"}), WithHook(recorder))

			w := httptest.NewRecorder()
			server.ServeHTTP(w, buildMessagesRequest(t, path, body))

			if w.Code != http.StatusOK {
				t.Fatalf("status = %d: %s", w.Code, w.Body.String())
			}
			if recorder.res == nil || recorder.res.TokensUsed == nil {
				t.Fatal("no usage reported to the hook")
			}
			got := recorder.res.TokensUsed
			if got.PromptTokens != 1000 || got.CompletionTokens != 20 || got.TotalTokens != 1020 {
				t.Errorf("tokens = %+v, want 1000, 20 and 1020", got)
			}
			if got.CachedTokens != 600 {
				t.Errorf("CachedTokens = %d, want 600", got.CachedTokens)
			}
			if got.CacheCreationTokens != 300 {
				t.Errorf("CacheCreationTokens = %d, want 300", got.CacheCreationTokens)
			}
			if got.Cost == nil || *got.Cost != cost || got.CostCurrency != "USD" {
				t.Errorf("cost = %v %q, want %v USD", got.Cost, got.CostCurrency, cost)
			}
		})
	}
}
