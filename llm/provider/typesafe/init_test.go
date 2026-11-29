package typesafe_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/bornholm/genai/llm/provider/typesafe"
)

// TestFactoryGoesThroughTheTransport asserts that the decision client the
// factory builds sends its requests through the configured transport.
func TestFactoryGoesThroughTheTransport(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "nothing here", http.StatusNotFound)
	}))
	defer server.Close()

	var seen int
	client, err := provider.Create(context.Background(), provider.WithDecision(typesafe.Name, typesafe.Options{
		CommonOptions: provider.CommonOptions{
			BaseURL: server.URL,
			APIKey:  "key",
			Transport: func(next http.RoundTripper) http.RoundTripper {
				return roundTripperFunc(func(req *http.Request) (*http.Response, error) {
					seen++
					return next.RoundTrip(req)
				})
			},
		},
	}))
	if err != nil {
		t.Fatal(err)
	}
	_, _ = client.(llm.DecisionClient).Decision(context.Background(), "state", llm.Questions{"q": llm.NoulQuestion{Instructions: "Urgent?"}})
	if seen == 0 {
		t.Error("the request did not go through the configured transport")
	}
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }
