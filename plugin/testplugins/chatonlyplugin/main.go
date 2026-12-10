// Command chatonlyplugin serves chat completion only, like a plugin written
// before the newer capabilities existed: the host must refuse to configure
// any other capability on it.
package main

import (
	"context"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/plugin/sdk"
)

func main() {
	sdk.Serve(sdk.Config{
		Name:    "chatonly",
		Version: "0.0.1",
		ChatCompletion: func(ctx context.Context, opts sdk.Options) (llm.ChatCompletionClient, error) {
			return chatClient{}, nil
		},
	})
}

type chatClient struct{}

func (chatClient) ChatCompletion(ctx context.Context, funcs ...llm.ChatCompletionOptionFunc) (llm.ChatCompletionResponse, error) {
	return llm.NewChatCompletionResponse(llm.NewMessage(llm.RoleAssistant, "chat only"), llm.NewChatCompletionUsage(0, 0, 0)), nil
}
