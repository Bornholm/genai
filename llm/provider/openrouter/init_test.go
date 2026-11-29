package openrouter

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/bornholm/genai/llm/provider"
)

// TestNewSDKClientHonoursTheBaseURLAndTheTransport asserts that the SDK
// client of chat completion, embeddings and transcription goes to the
// configured base URL, through the configured transport.
func TestNewSDKClientHonoursTheBaseURLAndTheTransport(t *testing.T) {
	var paths []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		paths = append(paths, r.URL.Path)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":{}}`))
	}))
	defer server.Close()

	var seen int
	opts := defaultOptions()
	opts.CommonOptions = provider.CommonOptions{
		BaseURL: server.URL + "/api/v1/",
		APIKey:  "key",
		Transport: func(next http.RoundTripper) http.RoundTripper {
			return roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				seen++
				return next.RoundTrip(req)
			})
		},
	}
	_, _ = newSDKClient(opts).GetCurrentAPIKey(context.Background())

	if len(paths) != 1 || paths[0] != "/api/v1/key" {
		t.Errorf("requests reached %v, want the configured base URL", paths)
	}
	if seen != 1 {
		t.Errorf("the transport saw %d requests", seen)
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }
