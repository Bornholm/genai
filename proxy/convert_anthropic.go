package proxy

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"strings"

	"github.com/bornholm/genai/llm"
	"github.com/google/uuid"
	"github.com/pkg/errors"
)

// ---- Anthropic Messages wire types --------------------------------------

// anthropicMessagesRequest mirrors the Anthropic /v1/messages request body.
type anthropicMessagesRequest struct {
	Model         string                   `json:"model"`
	MaxTokens     int                      `json:"max_tokens"`
	Messages      []anthropicMessage       `json:"messages"`
	System        any                      `json:"system,omitempty"` // string or []content block
	Tools         []anthropicTool          `json:"tools,omitempty"`
	ToolChoice    json.RawMessage          `json:"tool_choice,omitempty"`
	Temperature   *float64                 `json:"temperature,omitempty"`
	TopP          *float64                 `json:"top_p,omitempty"`
	TopK          *int                     `json:"top_k,omitempty"`
	StopSequences []string                 `json:"stop_sequences,omitempty"`
	Stream        bool                     `json:"stream,omitempty"`
	Thinking      *anthropicThinkingConfig `json:"thinking,omitempty"`
	OutputConfig  *anthropicOutputConfig   `json:"output_config,omitempty"`
	// OutputFormat is the top-level field of the structured outputs beta,
	// which output_config.format replaced.
	OutputFormat *anthropicOutputFormat `json:"output_format,omitempty"`
}

// anthropicOutputConfig is output_config: the effort of an adaptive thinking
// model and the format of a structured output.
type anthropicOutputConfig struct {
	Effort string                 `json:"effort,omitempty"` // "low" | "medium" | "high" | "xhigh" | "max"
	Format *anthropicOutputFormat `json:"format,omitempty"`
}

// anthropicOutputFormat is the format of a structured output.
type anthropicOutputFormat struct {
	Type   string `json:"type"` // "json_schema"
	Schema any    `json:"schema,omitempty"`
}

// messagesResponseSchemaName names the response schema of a Messages request,
// which has none: OpenAI requires one, of letters, digits, _ and -.
const messagesResponseSchemaName = "response"

// messagesEfforts maps output_config.effort to the reasoning effort the
// providers take. max has no counterpart and is left out: the model's
// default effort applies.
var messagesEfforts = map[string]llm.ReasoningEffort{
	"low":    llm.ReasoningEffortLow,
	"medium": llm.ReasoningEffortMedium,
	"high":   llm.ReasoningEffortHigh,
	"xhigh":  llm.ReasoningEffortXHigh,
}

// anthropicThinkingConfig configures Anthropic's "extended thinking" feature.
type anthropicThinkingConfig struct {
	Type         string `json:"type"` // "enabled" | "disabled" | "adaptive"
	BudgetTokens *int   `json:"budget_tokens,omitempty"`
}

// anthropicMessage is a single turn in the conversation. Content is either a
// plain string or an array of content blocks (decoded as []any / map[string]any).
type anthropicMessage struct {
	Role    string `json:"role"` // "user" | "assistant"
	Content any    `json:"content"`
}

// anthropicTool mirrors an Anthropic tool definition.
type anthropicTool struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"input_schema,omitempty"`
}

// anthropicUsage mirrors the "usage" object of an Anthropic Messages response.
type anthropicUsage struct {
	InputTokens              int64 `json:"input_tokens"`
	OutputTokens             int64 `json:"output_tokens"`
	CacheCreationInputTokens int64 `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     int64 `json:"cache_read_input_tokens,omitempty"`
}

// anthropicMessagesResponse mirrors the Anthropic /v1/messages response body.
// Content blocks are encoded as plain maps so each block type only carries
// the fields it actually needs.
type anthropicMessagesResponse struct {
	ID           string           `json:"id"`
	Type         string           `json:"type"`
	Role         string           `json:"role"`
	Model        string           `json:"model"`
	Content      []map[string]any `json:"content"`
	StopReason   string           `json:"stop_reason"`
	StopSequence *string          `json:"stop_sequence"`
	Usage        anthropicUsage   `json:"usage"`
}

// ---- Request conversion ---------------------------------------------------

// declaresAnthropicTool reports whether tools holds a tool of that name.
func declaresAnthropicTool(tools []anthropicTool, name string) bool {
	if name == "" {
		return false
	}
	for _, tool := range tools {
		if tool.Name == name {
			return true
		}
	}
	return false
}

// ParseMessagesRequest converts an Anthropic Messages JSON body to llm options.
//
// cache_control hints are carried over as sent, on system, user, tool_result
// and assistant blocks. The anthropic provider then checks them as the API
// does (type ephemeral, ttl 5m or 1h, at most four breakpoints), so a request
// with an invalid hint fails with a 400 invalid_request_error rather than
// having it silently dropped.
//
// It runs before the handler decides to relay a streaming request, so what it
// refuses is refused on every path: only what the Messages API refuses too,
// such as a json_schema output format without an object schema.
func ParseMessagesRequest(body json.RawMessage) (model string, stream bool, opts []llm.ChatCompletionOptionFunc, err error) {
	var req anthropicMessagesRequest
	if err = json.Unmarshal(body, &req); err != nil {
		return "", false, nil, errors.Wrap(err, "could not parse messages request")
	}

	model = req.Model
	stream = req.Stream

	messages, err := convertAnthropicMessages(req.System, req.Messages)
	if err != nil {
		return "", false, nil, errors.Wrap(err, "could not convert messages")
	}
	opts = append(opts, llm.WithMessages(messages...))

	if req.MaxTokens > 0 {
		opts = append(opts, llm.WithMaxCompletionTokens(req.MaxTokens))
	}

	if req.Temperature != nil {
		opts = append(opts, llm.WithTemperature(*req.Temperature))
	}

	// top_p and stop_sequences have direct OpenAI equivalents and travel as
	// extra fields. top_k has none: OpenAI rejects unknown arguments, so it is
	// dropped rather than risk a 400 on every request routed to an OpenAI
	// backend, though the anthropic provider would forward it.
	extra := map[string]any{}
	if req.TopP != nil {
		extra["top_p"] = *req.TopP
	}
	if len(req.StopSequences) > 0 {
		extra["stop"] = req.StopSequences
	}
	if len(extra) > 0 {
		opts = append(opts, llm.WithExtraFields(extra))
	}
	if req.TopK != nil {
		slog.Debug("ignoring unsupported anthropic request field", slog.Int("top_k", *req.TopK))
	}

	if len(req.Tools) > 0 {
		tools := make([]llm.Tool, 0, len(req.Tools))
		for _, t := range req.Tools {
			schema := t.InputSchema
			if schema == nil {
				schema = map[string]any{}
			}
			tools = append(tools, llm.NewFuncTool(t.Name, t.Description, schema, nil))
		}
		opts = append(opts, llm.WithTools(tools...))
	}

	if len(req.ToolChoice) > 0 {
		var toolChoice map[string]any
		if jsonErr := json.Unmarshal(req.ToolChoice, &toolChoice); jsonErr == nil {
			switch toolChoice["type"] {
			case "auto":
				opts = append(opts, llm.WithToolChoice(llm.ToolChoiceAuto))
			case "any":
				opts = append(opts, llm.WithToolChoice(llm.ToolChoiceRequired))
			case "none":
				opts = append(opts, llm.WithToolChoice(llm.ToolChoiceNone))
			case "tool":
				// llm.ToolChoice cannot name a tool. The OpenAI object form,
				// which extra fields follow, carries the name: the openai
				// provider forwards it and the anthropic one translates it.
				opts = append(opts, llm.WithToolChoice(llm.ToolChoiceRequired))
				// A tool the request does not declare stays required: an
				// OpenAI backend would refuse the object naming it.
				if name, _ := toolChoice["name"].(string); declaresAnthropicTool(req.Tools, name) {
					opts = append(opts, llm.WithExtraFields(map[string]any{
						"tool_choice": map[string]any{"type": "function", "function": map[string]any{"name": name}},
					}))
				}
			}
			// OpenAI accepts parallel_tool_calls only next to tools, and there is
			// nothing to disable when they are forbidden.
			if disable, _ := toolChoice["disable_parallel_tool_use"].(bool); disable && len(req.Tools) > 0 && toolChoice["type"] != "none" {
				opts = append(opts, llm.WithExtraFields(map[string]any{"parallel_tool_calls": false}))
			}
		}
	} else if len(req.Tools) > 0 {
		// Anthropic's API defaults to "auto" when tools are provided without
		// an explicit tool_choice. llm.NewChatCompletionOptions defaults to
		// ToolChoiceNone, which would silently prevent the model from ever
		// calling a tool.
		opts = append(opts, llm.WithToolChoice(llm.ToolChoiceAuto))
	}

	if reasoning := messagesReasoning(req.Thinking, req.OutputConfig); reasoning != nil {
		opts = append(opts, llm.WithReasoning(reasoning))
	}

	format := req.OutputFormat
	if req.OutputConfig != nil && req.OutputConfig.Format != nil {
		format = req.OutputConfig.Format
	}
	if format != nil {
		schema, err := messagesResponseSchema(format)
		if err != nil {
			return "", false, nil, err
		}
		if schema != nil {
			opts = append(opts, llm.WithJSONResponse(schema))
		}
	}

	return model, stream, opts, nil
}

// messagesResponseSchema reads the format of a structured output. The
// Messages API knows json_schema only, and it decodes under the schema: the
// response schema is not strict all the same, so that a schema the Messages
// API accepts, with optional properties for instance, is not refused by an
// OpenAI backend, which asks more of a strict one.
//
// A json_schema without an object schema is refused, as the Messages API
// would. Another type is left to the backend: it returns no schema, so the
// converted request goes without a format, and a streaming request relayed to
// a backend speaking the Messages API keeps it as sent.
func messagesResponseSchema(format *anthropicOutputFormat) (llm.ResponseSchema, error) {
	if format.Type != "json_schema" {
		slog.Debug("ignoring unsupported anthropic output format", slog.String("type", format.Type))
		return nil, nil
	}
	schema, ok := format.Schema.(map[string]any)
	if !ok {
		return nil, errors.New("output format schema must be a JSON object when type is json_schema")
	}
	return llm.NewResponseSchema(messagesResponseSchemaName, "", schema).WithStrict(false), nil
}

// messagesReasoning reads the reasoning options of a Messages request:
// thinking enabled, with its budget if any, adaptive or disabled, and the
// effort output_config gives. Nil means the request says nothing, the model
// then thinks if it does by default.
func messagesReasoning(thinking *anthropicThinkingConfig, output *anthropicOutputConfig) *llm.ReasoningOptions {
	var reasoning llm.ReasoningOptions
	set := false
	if thinking != nil {
		switch thinking.Type {
		case "enabled", "adaptive":
			enabled := true
			reasoning.Enabled = &enabled
			if thinking.Type == "enabled" && thinking.BudgetTokens != nil {
				budget := *thinking.BudgetTokens
				reasoning.MaxTokens = &budget
			}
			set = true
		case "disabled":
			enabled := false
			reasoning.Enabled = &enabled
			set = true
		}
	}
	if output != nil {
		if effort, known := messagesEfforts[output.Effort]; known {
			reasoning.Effort = &effort
			set = true
		}
	}
	if !set {
		return nil
	}
	return &reasoning
}

// ConvertAnthropicMessagesJSON converts a JSON array of Anthropic Messages
// API turns into genai's internal []llm.Message representation. The "system"
// prompt (if any) is expected to be carried separately, by
// ConvertAnthropicSystemJSON.
func ConvertAnthropicMessagesJSON(messagesJSON json.RawMessage) ([]llm.Message, error) {
	var messages []anthropicMessage
	if err := json.Unmarshal(messagesJSON, &messages); err != nil {
		return nil, errors.Wrap(err, "could not unmarshal messages")
	}

	return convertAnthropicMessages(nil, messages)
}

// ConvertAnthropicSystemJSON converts the top-level "system" field of an
// Anthropic Messages request into system messages. It is the counterpart of
// ConvertAnthropicMessagesJSON, which converts the conversation turns and
// leaves the system prompt to this function.
//
// It exists for callers that rebuild the messages of a request themselves,
// after rewriting them: ParseMessagesRequest handles both halves at once, but a
// caller that goes through ConvertAnthropicMessagesJSON has to convert the
// system prompt too, or drop it.
//
// systemJSON is the raw value of the field, either a string or an array of text
// blocks that may each carry a cache_control breakpoint. A nil or empty value
// yields no message, since the field is optional.
func ConvertAnthropicSystemJSON(systemJSON json.RawMessage) ([]llm.Message, error) {
	if len(systemJSON) == 0 {
		return nil, nil
	}

	var system any
	if err := json.Unmarshal(systemJSON, &system); err != nil {
		return nil, errors.Wrap(err, "could not unmarshal system prompt")
	}

	return convertAnthropicSystem(system)
}

// convertAnthropicMessages converts the system prompt and conversation
// messages of an Anthropic Messages request into llm.Message values.
func convertAnthropicMessages(system any, messages []anthropicMessage) ([]llm.Message, error) {
	out := make([]llm.Message, 0, len(messages)+1)

	systemMessages, err := convertAnthropicSystem(system)
	if err != nil {
		return nil, err
	}
	out = append(out, systemMessages...)

	for _, m := range messages {
		switch m.Role {
		case "user":
			msgs, err := convertAnthropicUserMessage(m.Content)
			if err != nil {
				return nil, err
			}
			out = append(out, msgs...)
		case "assistant":
			msgs, cacheControl, err := convertAnthropicAssistantMessage(m.Content)
			if err != nil {
				return nil, err
			}
			// The hint goes on the last message of the turn or, when the turn
			// yields none, on the end of the previous one, as the anthropic
			// provider does: it still means "cache everything so far".
			out = withTrailingCacheControl(append(out, msgs...), cacheControl)
		default:
			text, attachments, cacheControl, err := extractAnthropicContentParts(m.Content)
			if err != nil {
				return nil, errors.Wrapf(err, "could not convert content for role %s", m.Role)
			}
			out = append(out, newMessageWithParts(normalizeRole(m.Role), text, attachments, cacheControl))
		}
	}

	return out, nil
}

// convertAnthropicSystem converts the "system" field (string or array of text
// blocks with optional cache_control) into one or more system messages.
func convertAnthropicSystem(system any) ([]llm.Message, error) {
	if system == nil {
		return nil, nil
	}

	switch v := system.(type) {
	case string:
		if v == "" {
			return nil, nil
		}
		return []llm.Message{llm.NewMessage(llm.RoleSystem, v)}, nil
	case []any:
		out := make([]llm.Message, 0, len(v))
		for _, item := range v {
			block, ok := item.(map[string]any)
			if !ok {
				continue
			}
			text, _ := block["text"].(string)
			if text == "" {
				continue
			}
			if cc := extractCacheControl(block["cache_control"]); cc != nil {
				out = append(out, llm.NewMessageWithCacheControl(llm.RoleSystem, text, cc))
			} else {
				out = append(out, llm.NewMessage(llm.RoleSystem, text))
			}
		}
		return out, nil
	default:
		return nil, errors.Errorf("unsupported system prompt type %T", system)
	}
}

// convertAnthropicUserMessage converts a "user" message's content into one or
// more llm.Message values. Each tool_result block becomes its own
// llm.ToolMessage; any remaining text/image/document blocks are combined into
// a single user message.
func convertAnthropicUserMessage(content any) ([]llm.Message, error) {
	blocks, ok := content.([]any)
	if !ok {
		text, attachments, cacheControl, err := extractAnthropicContentParts(content)
		if err != nil {
			return nil, errors.Wrap(err, "could not convert user message content")
		}
		if text == "" && len(attachments) == 0 {
			return nil, nil
		}
		return []llm.Message{newMessageWithParts(llm.RoleUser, text, attachments, cacheControl)}, nil
	}

	var out []llm.Message
	var otherBlocks []any

	for _, item := range blocks {
		block, ok := item.(map[string]any)
		if !ok {
			continue
		}

		if block["type"] != "tool_result" {
			otherBlocks = append(otherBlocks, item)
			continue
		}

		toolUseID, _ := block["tool_use_id"].(string)
		text, attachments, contentCacheControl, err := extractAnthropicContentParts(block["content"])
		if err != nil {
			return nil, errors.Wrap(err, "could not convert tool_result content")
		}
		if isError, _ := block["is_error"].(bool); isError {
			text = "Error: " + text
		}

		toolMessage := llm.NewToolMessage(toolUseID, llm.NewToolResult(text, attachments...))
		cacheControl := extractCacheControl(block["cache_control"])
		if cacheControl == nil {
			cacheControl = contentCacheControl
		}
		if cacheControl != nil {
			llm.SetCacheControl(toolMessage, cacheControl)
		}
		out = append(out, toolMessage)
	}

	if len(otherBlocks) > 0 {
		text, attachments, cacheControl, err := extractAnthropicContentParts(otherBlocks)
		if err != nil {
			return nil, errors.Wrap(err, "could not convert user message content")
		}
		if text != "" || len(attachments) > 0 {
			out = append(out, newMessageWithParts(llm.RoleUser, text, attachments, cacheControl))
		}
	}

	return out, nil
}

// convertAnthropicAssistantMessage converts an "assistant" message's content
// (which may mix text, thinking and tool_use blocks) into one or two
// llm.Message values: an optional text/reasoning message followed by an
// optional tool calls message. It also returns the last cache hint found on
// the blocks, left for the caller to place.
func convertAnthropicAssistantMessage(content any) ([]llm.Message, *llm.CacheControl, error) {
	blocks, ok := content.([]any)
	if !ok {
		text, _, _, err := extractAnthropicContentParts(content)
		if err != nil {
			return nil, nil, errors.Wrap(err, "could not convert assistant message content")
		}
		if text == "" {
			return nil, nil, nil
		}
		return []llm.Message{llm.NewMessage(llm.RoleAssistant, text)}, nil, nil
	}

	var (
		textBuf   strings.Builder
		reasoning strings.Builder
		details   []llm.ReasoningDetail
		toolCalls []llm.ToolCall

		cacheControl *llm.CacheControl
	)

	for _, item := range blocks {
		block, ok := item.(map[string]any)
		if !ok {
			continue
		}

		if cc := extractCacheControl(block["cache_control"]); cc != nil {
			cacheControl = cc
		}

		switch block["type"] {
		case "text":
			if t, ok := block["text"].(string); ok {
				textBuf.WriteString(t)
			}
		case "thinking":
			thinking, _ := block["thinking"].(string)
			signature, _ := block["signature"].(string)
			reasoning.WriteString(thinking)
			details = append(details, llm.ReasoningDetail{
				Type:      llm.ReasoningDetailTypeText,
				Text:      thinking,
				Signature: signature,
				Index:     len(details),
			})
		case "redacted_thinking":
			data, _ := block["data"].(string)
			details = append(details, llm.ReasoningDetail{
				Type:  llm.ReasoningDetailTypeEncrypted,
				Data:  data,
				Index: len(details),
			})
		case "tool_use":
			id, _ := block["id"].(string)
			name, _ := block["name"].(string)
			input := block["input"]
			if input == nil {
				input = map[string]any{}
			}
			raw, err := json.Marshal(input)
			if err != nil {
				return nil, nil, errors.Wrap(err, "could not marshal tool_use input")
			}
			toolCalls = append(toolCalls, llm.NewToolCall(id, name, string(raw)))
		}
	}

	text := textBuf.String()
	reasoningText := reasoning.String()
	hasReasoning := reasoningText != "" || len(details) > 0

	var out []llm.Message

	if len(toolCalls) == 0 {
		switch {
		case hasReasoning:
			out = append(out, llm.NewAssistantReasoningMessage(text, reasoningText, details))
		case text != "":
			out = append(out, llm.NewMessage(llm.RoleAssistant, text))
		}
		return out, cacheControl, nil
	}

	// Carry the assistant's text on the tool calls message itself rather than
	// emitting it as a separate assistant message: two consecutive assistant
	// messages are rejected by some providers.
	if hasReasoning {
		out = append(out, llm.NewReasoningToolCallsMessageWithContent(text, reasoningText, details, toolCalls...))
	} else {
		out = append(out, llm.NewToolCallsMessageWithContent(text, toolCalls...))
	}

	return out, cacheControl, nil
}

// withTrailingCacheControl puts the hint on the last message. System messages
// are hoisted out of the turns by the provider, so with only those before it
// the hint has no turn to land on and is dropped, as the provider would.
func withTrailingCacheControl(messages []llm.Message, cacheControl *llm.CacheControl) []llm.Message {
	if cacheControl != nil && len(messages) > 0 && messages[len(messages)-1].Role() != llm.RoleSystem {
		llm.SetCacheControl(messages[len(messages)-1], cacheControl)
	}

	return messages
}

// newMessageWithParts builds the simplest llm.Message variant that fits the
// given text/attachments/cache control combination.
func newMessageWithParts(role llm.Role, text string, attachments []llm.Attachment, cacheControl *llm.CacheControl) llm.Message {
	if len(attachments) > 0 {
		return withCacheControl(llm.NewMultimodalMessage(role, text, attachments...), cacheControl)
	}
	if cacheControl != nil {
		return llm.NewMessageWithCacheControl(role, text, cacheControl)
	}
	return llm.NewMessage(role, text)
}

// extractAnthropicContentParts extracts text, attachments and an optional
// cache control hint from an Anthropic content field (string or array of
// content blocks). It handles "text", "image" and "document" blocks; other
// block types (e.g. "tool_use", "tool_result") are ignored by this function
// and must be handled by the caller.
func extractAnthropicContentParts(raw any) (text string, attachments []llm.Attachment, cacheControl *llm.CacheControl, err error) {
	if raw == nil {
		return "", nil, nil, nil
	}

	switch v := raw.(type) {
	case string:
		return v, nil, nil, nil
	case []any:
		var buf strings.Builder
		for i, item := range v {
			block, ok := item.(map[string]any)
			if !ok {
				if s, ok := item.(string); ok {
					buf.WriteString(s)
					continue
				}
				slog.Warn("proxy: ignoring unsupported anthropic content block",
					slog.Int("index", i), slog.String("goType", fmt.Sprintf("%T", item)))
				continue
			}

			blockType := partTypeOf(block)
			// As in extractContentParts: a block without a declared type
			// that yields nothing as the medium its shape suggests is kept
			// as text. break, not continue, so its cache hint is read below.
			inferred := !hasDeclaredType(block)
			switch blockType {
			case "text", "input_text", "output_text":
				if t, ok := block["text"].(string); ok {
					buf.WriteString(t)
				}

			case "image", "image_url", "input_image":
				att, attErr := convertImagePart(block)
				if inferred && (attErr != nil || att == nil) {
					keepUntypedPart(&buf, block, i, blockType, attErr)
					break
				}
				if attErr != nil {
					slog.Error("proxy: could not convert anthropic image block",
						slog.Int("index", i), slog.Any("error", attErr))
					return "", nil, nil, errors.Wrap(attErr, "could not convert image block")
				}
				if att == nil {
					slog.Warn("proxy: anthropic image block carries no usable payload, dropping it",
						slog.Int("index", i), slog.Any("keys", mapKeys(block)))
					break
				}
				attachments = append(attachments, att)

			case "audio", "input_audio":
				att, attErr := convertAudioPart(block)
				if inferred && (attErr != nil || att == nil) {
					keepUntypedPart(&buf, block, i, blockType, attErr)
					break
				}
				if attErr != nil {
					slog.Error("proxy: could not convert anthropic audio block",
						slog.Int("index", i), slog.Any("error", attErr))
					return "", nil, nil, errors.Wrap(attErr, "could not convert audio block")
				}
				if att == nil {
					slog.Warn("proxy: anthropic audio block carries no usable payload, dropping it",
						slog.Int("index", i), slog.Any("keys", mapKeys(block)))
					break
				}
				attachments = append(attachments, att)

			case "document", "file", "input_file":
				// A "content" source (a PDF split into nested blocks) has no
				// payload of its own and is not supported.
				att, inlined, attErr := convertFilePart(block)
				if inferred && (attErr != nil || (att == nil && inlined == "")) {
					keepUntypedPart(&buf, block, i, blockType, attErr)
					break
				}
				if attErr != nil {
					slog.Error("proxy: could not convert anthropic document block",
						slog.Int("index", i), slog.Any("error", attErr))
					return "", nil, nil, errors.Wrap(attErr, "could not convert document block")
				}
				switch {
				case att != nil:
					attachments = append(attachments, att)
				case inlined != "":
					buf.WriteString(inlined)
				default:
					slog.Warn("proxy: anthropic document block carries no inlinable payload, dropping it",
						slog.Int("index", i), slog.Any("keys", mapKeys(block)))
				}

			case "tool_use", "tool_result", "thinking", "redacted_thinking", "server_tool_use", "web_search_tool_result":
				// Handled by the caller, or carrying nothing to forward here.
				slog.Debug("proxy: skipping structural anthropic block",
					slog.Int("index", i), slog.String("type", blockType))

			default:
				if inferred {
					keepUntypedPart(&buf, block, i, blockType, nil)
					break
				}
				// As in extractContentParts: an unknown block that still
				// carries text keeps it.
				if t, ok := block["text"].(string); ok && t != "" {
					slog.Warn("proxy: unsupported anthropic content block type, keeping its text",
						slog.Int("index", i), slog.String("type", blockType),
						slog.Any("keys", mapKeys(block)))
					buf.WriteString(t)
					break
				}
				slog.Warn("proxy: unsupported anthropic content block type, dropping it",
					slog.Int("index", i), slog.String("type", blockType),
					slog.Any("keys", mapKeys(block)))
			}

			if cc := extractCacheControl(block["cache_control"]); cc != nil {
				cacheControl = cc
			}
		}
		return buf.String(), attachments, cacheControl, nil
	default:
		return fmt.Sprintf("%v", raw), nil, nil, nil
	}
}

// convertAnthropicSource creates an llm.Attachment from an Anthropic content
// block "source" object. The declared source type is only a hint: clients do
// omit it, and some send a data URL under "data" or raw base64 under "url", so
// the payload itself decides how it is decoded.
func convertAnthropicSource(attachmentType llm.AttachmentType, source map[string]any) (llm.Attachment, error) {
	declared := declaredMIMEType(source)

	switch source["type"] {
	case "url":
		url := firstString(source, "url", "data")
		if url == "" {
			return nil, errors.New("missing source url")
		}
		return newPayloadAttachment(attachmentType, url, declared)
	default:
		// "base64", "file", or unset.
		data := firstString(source, "data", "url", "file_data")
		if data == "" {
			return nil, errors.New("missing attachment data")
		}
		return newPayloadAttachment(attachmentType, data, declared)
	}
}

// ---- Response conversion ---------------------------------------------------

// anthropicStopReason translates a finish reason to the stop_reason of the
// Messages API. Anthropic says why it refused in its own stop reason; the
// content filter of any other provider is the nearest thing to it.
func anthropicStopReason(reason llm.FinishReason) string {
	switch reason {
	case llm.FinishReasonLength:
		return "max_tokens"
	case llm.FinishReasonToolCalls:
		return "tool_use"
	case llm.FinishReasonContentFilter:
		return "refusal"
	default:
		return "end_turn"
	}
}

// FormatMessagesResponse converts a llm.ChatCompletionResponse to an
// Anthropic Messages JSON response.
func FormatMessagesResponse(res llm.ChatCompletionResponse, model string) any {
	var blocks []map[string]any

	if rr, ok := res.(llm.ReasoningChatCompletionResponse); ok {
		details := rr.ReasoningDetails()
		switch {
		case len(details) > 0:
			for _, d := range details {
				if d.Type == llm.ReasoningDetailTypeEncrypted {
					blocks = append(blocks, map[string]any{
						"type": "redacted_thinking",
						"data": d.Data,
					})
					continue
				}
				block := map[string]any{
					"type":     "thinking",
					"thinking": d.Text,
				}
				if d.Signature != "" {
					block["signature"] = d.Signature
				}
				blocks = append(blocks, block)
			}
		case rr.Reasoning() != "":
			blocks = append(blocks, map[string]any{
				"type":     "thinking",
				"thinking": rr.Reasoning(),
			})
		}
	}

	if content := res.Message().Content(); content != "" {
		blocks = append(blocks, map[string]any{
			"type": "text",
			"text": content,
		})
	}

	stopReason := anthropicStopReason(effectiveFinishReason(llm.FinishReasonOf(res), len(res.ToolCalls()) > 0))

	if toolCalls := res.ToolCalls(); len(toolCalls) > 0 {
		for _, tc := range toolCalls {
			blocks = append(blocks, map[string]any{
				"type":  "tool_use",
				"id":    tc.ID(),
				"name":  tc.Name(),
				"input": parseToolCallInput(tc.Parameters()),
			})
		}
	}

	if blocks == nil {
		blocks = []map[string]any{}
	}

	// genai folds the cache counters into PromptTokens, the Messages API keeps
	// them apart: input_tokens there excludes what was read from or written to
	// the cache, and a client pricing the call off an input_tokens carrying them
	// would overcharge. Split them back out, as the streamed path does. This
	// assumes the folding convention every in-repo provider follows; a
	// third-party llm.Client whose PromptTokens already excludes the cache
	// would be under-reported here.
	usage := res.Usage()
	out := anthropicUsage{
		InputTokens:  usage.PromptTokens(),
		OutputTokens: usage.CompletionTokens(),
	}
	type cachedUsage interface{ CachedTokens() int64 }
	if cu, ok := usage.(cachedUsage); ok {
		out.CacheReadInputTokens = cu.CachedTokens()
	}
	if cc, ok := usage.(llm.CacheCreationReportingUsage); ok {
		out.CacheCreationInputTokens = cc.CacheCreationTokens()
	}
	out.InputTokens -= out.CacheReadInputTokens + out.CacheCreationInputTokens
	if out.InputTokens < 0 {
		out.InputTokens = 0
	}

	return anthropicMessagesResponse{
		ID:         "msg_" + uuid.New().String(),
		Type:       "message",
		Role:       "assistant",
		Model:      model,
		Content:    blocks,
		StopReason: stopReason,
		Usage:      out,
	}
}

// parseToolCallInput decodes a llm.ToolCall's Parameters() (typically a JSON
// string) into a JSON object suitable for the "input" field of a tool_use block.
func parseToolCallInput(params any) any {
	switch p := params.(type) {
	case string:
		if p == "" {
			return map[string]any{}
		}
		var input any
		if err := json.Unmarshal([]byte(p), &input); err != nil {
			return map[string]any{}
		}
		return input
	case nil:
		return map[string]any{}
	default:
		return p
	}
}

// ---- Token count estimation -------------------------------------------------

// estimatedCharsPerToken is a rough Claude-tokenizer approximation: there is
// no Anthropic tokenizer available in Go, and using an OpenAI tokenizer
// (different vocabulary/BPE) would give a false sense of precision. This is
// only meant to be in the right order of magnitude for context-window
// management — it must not be used for billing.
const estimatedCharsPerToken = 4

// estimatedTokensPerImage is a flat per-image token estimate, used because
// the proxy does not decode image dimensions.
const estimatedTokensPerImage = 1600

// EstimateTokenCount returns an approximate input token count for an
// Anthropic Messages request body. This is a heuristic (~chars/4, plus a flat
// per-image estimate) and not an exact count.
func EstimateTokenCount(body json.RawMessage) int {
	var req anthropicMessagesRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return len(body) / estimatedCharsPerToken
	}

	var totalChars int
	var imageCount int

	switch v := req.System.(type) {
	case string:
		totalChars += len(v)
	case []any:
		if raw, err := json.Marshal(v); err == nil {
			totalChars += len(raw)
		}
	}

	for _, m := range req.Messages {
		switch v := m.Content.(type) {
		case string:
			totalChars += len(v)
		case []any:
			for _, item := range v {
				block, ok := item.(map[string]any)
				if !ok {
					continue
				}
				if block["type"] == "image" {
					imageCount++
					continue
				}
				if raw, err := json.Marshal(block); err == nil {
					totalChars += len(raw)
				}
			}
		}
	}

	for _, t := range req.Tools {
		totalChars += len(t.Name) + len(t.Description)
		if raw, err := json.Marshal(t.InputSchema); err == nil {
			totalChars += len(raw)
		}
	}

	return totalChars/estimatedCharsPerToken + imageCount*estimatedTokensPerImage
}
