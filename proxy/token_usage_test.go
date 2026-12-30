package proxy

import (
	"testing"

	"github.com/bornholm/genai/llm"
)

// The counters only some providers report reach the hooks, on a full response
// as on a stream: a proxy bills the tokens written to a cache at another rate.
func TestTokenUsageOfKeepsTheOptionalCounters(t *testing.T) {
	usage := llm.NewChatCompletionUsageWithCacheCreation(1000, 20, 1020, 600, 300)
	got := tokenUsageOf(usage)
	if got.PromptTokens != 1000 || got.CompletionTokens != 20 || got.TotalTokens != 1020 {
		t.Errorf("tokens = %+v, want 1000, 20 and 1020", got)
	}
	if got.CachedTokens != 600 {
		t.Errorf("CachedTokens = %d, want 600", got.CachedTokens)
	}
	if got.CacheCreationTokens != 300 {
		t.Errorf("CacheCreationTokens = %d, want 300", got.CacheCreationTokens)
	}
	if got.Cost != nil {
		t.Errorf("Cost = %v, want none reported", *got.Cost)
	}
}
