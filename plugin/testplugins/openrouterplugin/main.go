// Command openrouterplugin wraps the in-tree openrouter provider in a plugin,
// so that image generation can be tried for real through the plugin
// protocol (see TestOpenRouterImageGeneration in llm/provider/plugin).
package main

import (
	"context"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/bornholm/genai/llm/provider/openrouter"
	"github.com/bornholm/genai/plugin/sdk"
	"github.com/pkg/errors"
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
		ImageGeneration: func(ctx context.Context, opts sdk.Options) (llm.ImageGenerationClient, error) {
			o, err := decode(opts)
			if err != nil {
				return nil, err
			}
			// The image client is asserted on the client provider.Create
			// returns, as every caller of an optional capability does.
			client, err := provider.Create(ctx, provider.WithImageGeneration(openrouter.Name, *o))
			if err != nil {
				return nil, err
			}
			images, ok := client.(llm.ImageGenerationClient)
			if !ok {
				return nil, errors.Errorf("provider %q does not offer image generation", openrouter.Name)
			}
			return images, nil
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
