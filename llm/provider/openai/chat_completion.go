package openai

import (
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"sync/atomic"

	"github.com/bornholm/genai/llm"
	"github.com/openai/openai-go"
	"github.com/openai/openai-go/option"
	"github.com/pkg/errors"
)

type ChatCompletionClient struct {
	client openai.Client
	params ParamsBuilder
}

// ChatCompletion implements llm.Client.
func (c *ChatCompletionClient) ChatCompletion(ctx context.Context, funcs ...llm.ChatCompletionOptionFunc) (llm.ChatCompletionResponse, error) {
	opts := llm.NewChatCompletionOptions(funcs...)

	// Validate options before proceeding
	if err := opts.Validate(); err != nil {
		return nil, errors.WithStack(err)
	}

	params, err := c.params.BuildParams(ctx, opts)
	if err != nil {
		return nil, errors.WithStack(err)
	}

	var httpRes *http.Response

	completion, err := c.client.Chat.Completions.New(ctx, *params, option.WithResponseInto(&httpRes))
	if err != nil {
		if httpRes != nil {
			body, _ := io.ReadAll(httpRes.Body)
			return nil, errors.WithStack(llm.RateLimitError(httpRes.StatusCode, string(body)))
		}

		return nil, errors.WithStack(err)
	}

	if len(completion.Choices) == 0 {
		return nil, errors.WithStack(llm.ErrNoMessage)
	}

	openaiMessage := completion.Choices[0].Message

	var reasoning string
	if rf, ok := openaiMessage.JSON.ExtraFields["reasoning_content"]; ok {
		_ = json.Unmarshal([]byte(rf.Raw()), &reasoning)
	}

	var message llm.Message
	if reasoning != "" {
		message = llm.NewAssistantReasoningMessage(openaiMessage.Content, reasoning, nil)
	} else {
		message = llm.NewMessage(llm.RoleAssistant, openaiMessage.Content)
	}

	toolCalls := make([]llm.ToolCall, 0)

	for _, tc := range openaiMessage.ToolCalls {
		toolCalls = append(toolCalls, llm.NewToolCall(tc.ID, tc.Function.Name, tc.Function.Arguments))
	}

	// OpenAI compatible gateways (OpenRouter, LiteLLM) report what the call
	// actually cost in a non standard "cost" field of the usage object.
	// Reading it turns a billing guess into a measurement — but only when
	// the caller asked for it: OpenRouter needs `usage: {include: true}`,
	// which travels through ExtraFields.
	var usage llm.ChatCompletionUsage = llm.NewChatCompletionUsageWithCache(
		completion.Usage.PromptTokens,
		completion.Usage.CompletionTokens,
		completion.Usage.TotalTokens,
		completion.Usage.PromptTokensDetails.CachedTokens,
	)

	if cost, ok := extraCost(completion.Usage.JSON.ExtraFields); ok {
		usage = llm.NewChatCompletionUsageWithCost(
			completion.Usage.PromptTokens,
			completion.Usage.CompletionTokens,
			completion.Usage.TotalTokens,
			completion.Usage.PromptTokensDetails.CachedTokens,
			cost,
			costCurrency,
		)
	}

	finish := llm.ParseOpenAIFinishReason(completion.Choices[0].FinishReason)
	if reasoning != "" {
		return llm.NewChatCompletionResponseWithReasoning(message, usage, reasoning, nil, toolCalls...).WithFinishReason(finish), nil
	}
	return llm.NewChatCompletionResponse(message, usage, toolCalls...).WithFinishReason(finish), nil
}

// ChatCompletionStream implements llm.ChatCompletionStreamingClient.
func (c *ChatCompletionClient) ChatCompletionStream(ctx context.Context, funcs ...llm.ChatCompletionOptionFunc) (<-chan llm.StreamChunk, error) {
	opts := llm.NewChatCompletionOptions(funcs...)

	// Validate options before proceeding
	if err := opts.Validate(); err != nil {
		return nil, errors.WithStack(err)
	}

	// Check if params builder supports streaming
	streamingBuilder, ok := c.params.(interface {
		BuildStreamingParams(ctx context.Context, opts *llm.ChatCompletionOptions) (*openai.ChatCompletionNewParams, error)
	})

	var params *openai.ChatCompletionNewParams
	var err error

	if ok {
		params, err = streamingBuilder.BuildStreamingParams(ctx, opts)
	} else {
		params, err = c.params.BuildParams(ctx, opts)
	}

	if err != nil {
		return nil, errors.WithStack(err)
	}

	var httpRes *http.Response

	stream := c.client.Chat.Completions.NewStreaming(ctx, *params, option.WithResponseInto(&httpRes))

	chunks := make(chan llm.StreamChunk, 10)

	var (
		promptTokens     atomic.Int64
		completionTokens atomic.Int64
		totalTokens      atomic.Int64
		cachedTokens     atomic.Int64
		cost             atomic.Uint64 // float64 bits, see math.Float64bits/Float64frombits
		costReported     atomic.Bool
		usageReported    atomic.Bool
	)

	// currentUsage snapshots the counters published by the provider so far.
	currentUsage := func() llm.ChatCompletionUsage {
		if costReported.Load() {
			return llm.NewChatCompletionUsageWithCost(
				promptTokens.Load(),
				completionTokens.Load(),
				totalTokens.Load(),
				cachedTokens.Load(),
				math.Float64frombits(cost.Load()),
				costCurrency,
			)
		}
		return llm.NewChatCompletionUsageWithCache(
			promptTokens.Load(),
			completionTokens.Load(),
			totalTokens.Load(),
			cachedTokens.Load(),
		)
	}

	// send gives up if the consumer abandoned the channel; sendTerminal takes
	// the buffer slot first so that the chunk ending the stream survives a
	// cancellation it is often there to report. See llm.SendChunk.
	send := func(chunk llm.StreamChunk) { llm.SendChunk(ctx, chunks, chunk) }
	sendTerminal := func(chunk llm.StreamChunk) { llm.SendTerminalChunk(ctx, chunks, chunk) }

	go func() {
		defer close(chunks)
		defer stream.Close()

		// The finish reason comes on the last chunk with a choice, which may
		// be followed by a usage-only chunk: it is kept for the completion
		// chunk.
		var finish llm.FinishReason
		var finished bool

		for stream.Next() {
			chunk := stream.Current()

			// llm.UsagePublishesCounters is the one definition of "the provider
			// reported something", shared with the accounting side: a gateway
			// publishing only cached tokens, or only a cost, has measured the
			// call as surely as one publishing token counts.
			reportedUsage := llm.NewChatCompletionUsageWithCache(
				chunk.Usage.PromptTokens,
				chunk.Usage.CompletionTokens,
				chunk.Usage.TotalTokens,
				chunk.Usage.PromptTokensDetails.CachedTokens,
			)
			reportedCost, hasCost := extraCost(chunk.Usage.JSON.ExtraFields)

			if llm.UsagePublishesCounters(reportedUsage) || (hasCost && reportedCost > 0) {
				usageReported.Store(true)
				promptTokens.Store(chunk.Usage.PromptTokens)
				completionTokens.Store(chunk.Usage.CompletionTokens)
				totalTokens.Store(chunk.Usage.TotalTokens)
				cachedTokens.Store(chunk.Usage.PromptTokensDetails.CachedTokens)

				if hasCost {
					cost.Store(math.Float64bits(reportedCost))
					costReported.Store(true)
				}
			}

			if len(chunk.Choices) == 0 {
				continue
			}

			choice := chunk.Choices[0]
			delta := choice.Delta
			if choice.FinishReason != "" {
				finished = true
			}
			if reason := llm.ParseOpenAIFinishReason(choice.FinishReason); reason != "" {
				finish = reason
			}

			// Create stream delta
			var toolCallDeltas []llm.ToolCallDelta
			for _, tc := range delta.ToolCalls {
				toolCallDeltas = append(toolCallDeltas, llm.NewToolCallDelta(
					int(tc.Index),
					tc.ID,
					tc.Function.Name,
					tc.Function.Arguments,
				))
			}

			var reasoning string
			if rf, ok := delta.JSON.ExtraFields["reasoning_content"]; ok {
				_ = json.Unmarshal([]byte(rf.Raw()), &reasoning)
			}

			var streamDelta llm.StreamDelta
			if reasoning != "" {
				streamDelta = llm.NewReasoningStreamDelta(
					llm.RoleAssistant,
					delta.Content,
					reasoning,
					nil,
					toolCallDeltas...,
				)
			} else {
				streamDelta = llm.NewStreamDelta(
					llm.RoleAssistant,
					delta.Content,
					toolCallDeltas...,
				)
			}

			// Most OpenAI-compatible backends only report usage in a final
			// chunk, but some gateways send it as the stream goes. Carrying
			// whatever has been published keeps it available to a consumer
			// whose stream is cut short before that final chunk.
			if usageReported.Load() {
				send(llm.NewStreamChunkWithUsage(streamDelta, currentUsage()))
			} else {
				send(llm.NewStreamChunk(streamDelta))
			}
		}

		var streamErr error
		if err := stream.Err(); err != nil {
			// httpRes is set as soon as the response headers arrive, so a
			// failure happening once the stream is flowing would otherwise be
			// rewritten into an HTTPError carrying the 200 of the stream and an
			// empty body — the SSE decoder has already consumed it — losing the
			// real error that alerting and retry decisions are made on.
			if httpRes != nil && (httpRes.StatusCode < 200 || httpRes.StatusCode > 299) {
				body, _ := io.ReadAll(httpRes.Body)
				streamErr = errors.WithStack(llm.RateLimitError(httpRes.StatusCode, string(body)))
			} else {
				streamErr = errors.WithStack(err)
			}
		} else if !finished && endedWithoutDone(httpRes) {
			// Some compatible backends send only [DONE]. A clean EOF with
			// neither marker can leave text or tool arguments cut in half.
			if err := ctx.Err(); err != nil {
				streamErr = errors.WithStack(err)
			} else {
				streamErr = errors.WithStack(llm.NewHTTPError(http.StatusBadGateway, "openai: the stream ended before the model finished its answer"))
			}
		}
		if streamErr != nil {
			if usageReported.Load() {
				sendTerminal(llm.NewErrorStreamChunkWithUsage(streamErr, currentUsage()))
			} else {
				sendTerminal(llm.NewErrorStreamChunk(streamErr))
			}
			return
		}

		// Send completion chunk
		sendTerminal(llm.NewCompleteStreamChunk(currentUsage()).WithFinishReason(finish))
	}()

	return chunks, nil
}

func NewChatCompletionClient(client openai.Client, params ParamsBuilder) *ChatCompletionClient {
	return &ChatCompletionClient{
		client: client,
		params: params,
	}
}

var _ llm.ChatCompletionClient = &ChatCompletionClient{}
var _ llm.ChatCompletionStreamingClient = &ChatCompletionClient{}
