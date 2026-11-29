package openrouter

import (
	"context"
	"strings"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/revrost/go-openrouter"
)

const Name provider.Name = "openrouter"

func init() {
	provider.RegisterChatCompletion(
		Name,
		defaultOptions,
		func(ctx context.Context, opts *Options) (llm.ChatCompletionClient, error) {
			return NewChatCompletionClient(newSDKClient(opts), opts.Model), nil
		},
	)

	provider.RegisterEmbeddings(
		Name,
		defaultOptions,
		func(ctx context.Context, opts *Options) (llm.EmbeddingsClient, error) {
			return NewEmbeddingsClient(newSDKClient(opts), opts.Model), nil
		},
	)

	provider.RegisterTranscription(
		Name,
		defaultOptions,
		func(ctx context.Context, opts *Options) (llm.TranscriptionClient, error) {
			return NewTranscriptionClient(newSDKClient(opts), opts.Model), nil
		},
	)

	provider.RegisterDecision(
		Name,
		defaultOptions,
		func(ctx context.Context, opts *Options) (llm.DecisionClient, error) {
			return NewDecisionClient(opts.HTTPClient(nil), opts.BaseURL, opts.APIKey, opts.Model), nil
		},
	)

	provider.RegisterImageGeneration(
		Name,
		defaultOptions,
		func(ctx context.Context, opts *Options) (llm.ImageGenerationClient, error) {
			return NewImageGenerationClient(opts.HTTPClient(nil), opts.BaseURL, opts.APIKey, opts.Model), nil
		},
	)

	provider.RegisterDiscovery(
		Name,
		defaultOptions,
		func(ctx context.Context, opts *Options) (llm.DiscoveryClient, error) {
			return NewDiscoveryClient(opts.HTTPClient(nil), opts.BaseURL, opts.APIKey), nil
		},
	)
}

// newSDKClient returns the OpenRouter SDK client of chat completion,
// embeddings and transcription, at the configured base URL when there is one
// (the SDK's own URL otherwise, which these three capabilities used whatever
// the configuration before), its requests going through the configured
// headers and transport when there are any.
func newSDKClient(opts *Options) *openrouter.Client {
	config := openrouter.DefaultConfig(opts.APIKey)
	if baseURL := strings.TrimSuffix(opts.BaseURL, "/"); baseURL != "" {
		config.BaseURL = baseURL
	}
	if client := opts.HTTPClient(nil); client != nil {
		config.HTTPClient = client
	}
	return openrouter.NewClientWithConfig(*config)
}
