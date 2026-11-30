// Command openrouterplugin wraps the in-tree openrouter provider in a plugin,
// so that its capabilities can be tried for real through the plugin
// protocol (see TestOpenRouterTranscription in llm/provider/plugin).
package main

import (
	"context"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/bornholm/genai/llm/provider/openrouter"
	"github.com/bornholm/genai/plugin/sdk"
)

func main() {
	sdk.Serve(sdk.Config{
		Name:    "openrouter-plugin",
		Version: "0.0.1",
		ChatCompletion: func(ctx context.Context, opts sdk.Options) (llm.ChatCompletionClient, error) {
			o, err := decode(opts)
			if err != nil {
				return nil, err
			}
			return provider.Create(ctx, provider.WithChatCompletion(openrouter.Name, *o))
		},
		Transcription: func(ctx context.Context, opts sdk.Options) (llm.TranscriptionClient, error) {
			o, err := decode(opts)
			if err != nil {
				return nil, err
			}
			return provider.Create(ctx, provider.WithTranscription(openrouter.Name, *o))
		},
	})
}

func decode(opts sdk.Options) (*openrouter.Options, error) {
	o := &openrouter.Options{CommonOptions: provider.CommonOptions{BaseURL: "https://openrouter.ai/api/v1"}}
	if err := opts.Decode(o); err != nil {
		return nil, err
	}
	return o, nil
}
