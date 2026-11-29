package openrouter

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/bornholm/genai/llm"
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

// TestFactoriesGoThroughTheTransport asserts that the decision, image
// generation and discovery clients the factories build send their requests
// through the configured transport.
func TestFactoriesGoThroughTheTransport(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "nothing here", http.StatusNotFound)
	}))
	defer server.Close()

	var seen int
	common := provider.CommonOptions{
		BaseURL: server.URL + "/api/v1",
		APIKey:  "key",
		Model:   "m",
		Transport: func(next http.RoundTripper) http.RoundTripper {
			return roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				seen++
				return next.RoundTrip(req)
			})
		},
	}
	ctx := context.Background()
	for name, c := range map[string]struct {
		option provider.OptionFunc
		call   func(client any)
	}{
		"decision": {provider.WithDecision(Name, Options{CommonOptions: common}), func(client any) {
			_, _ = client.(llm.DecisionClient).Decision(ctx, "state", llm.Questions{"q": llm.NoulQuestion{Instructions: "Urgent?"}})
		}},
		"image generation": {provider.WithImageGeneration(Name, Options{CommonOptions: common}), func(client any) {
			_, _ = client.(llm.ImageGenerationClient).ImageGeneration(ctx, "a cat")
		}},
		"discovery": {provider.WithDiscovery(Name, Options{CommonOptions: common}), func(client any) {
			_, _ = client.(llm.DiscoveryClient).Models(ctx)
		}},
	} {
		seen = 0
		client, err := provider.Create(ctx, c.option)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		c.call(client)
		if seen == 0 {
			t.Errorf("%s: the request did not go through the configured transport", name)
		}
	}
}
