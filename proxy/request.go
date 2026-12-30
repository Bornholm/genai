package proxy

import (
	"encoding/json"
	"net/http"

	"github.com/bornholm/genai/llm"
)

type RequestType string

const (
	RequestTypeChatCompletion RequestType = "chat_completion"
	RequestTypeEmbedding      RequestType = "embedding"
	RequestTypeModels         RequestType = "models"
	RequestTypeMessage        RequestType = "message"
	RequestTypeCountTokens    RequestType = "count_tokens"
	// RequestTypeDecision evaluates a state against typed questions, see
	// llm.DecisionClient. Body holds the request in the TypeSafe wire format,
	// and the state and questions sent upstream are read from it once the
	// pre-request hooks have run. The model is req.Model, as on the other
	// routes, whatever the body names.
	RequestTypeDecision RequestType = "decision"
)

// ProxyRequest encapsulates any request transiting through the proxy.
type ProxyRequest struct {
	Type    RequestType
	Model   string      // model requested by the client
	UserID  string      // extracted identity (API key, header, JWT…)
	Headers http.Header // original headers
	// SessionID names the conversation the request belongs to, for gateways
	// that route on it. The proxy reads it from the session header of a
	// coding agent (X-Session-Id, X-Claude-Code-Session-Id, session_id,
	// X-Opencode-Session) and a hook may set or replace it. A chat
	// completion or message request then passes it upstream, see
	// llm.WithSessionID and llm.ContextWithSessionID.
	SessionID string
	// Body is the raw request body. On a relayed Messages request (see
	// llm.MessagesRelayClient) Body is what goes upstream, as the hooks leave
	// it, and ChatOptions is not read at all: a hook that only rewrites
	// ChatOptions has no effect there. A hook that rewrites the conversation
	// must therefore update both.
	Body json.RawMessage

	// For chat completions — populated after parsing
	ChatOptions []llm.ChatCompletionOptionFunc

	// For embeddings — populated after parsing
	EmbeddingOptions []llm.EmbeddingsOptionFunc

	// Mutable metadata hooks can enrich
	Metadata map[string]any

	// Stream reports whether the client asked for a streamed response, on the
	// chat completion and Messages routes. A relayed Messages request is
	// always streamed.
	Stream bool
	// Timing records when the exchange reached each of its stages. It lives
	// on the request rather than on the response because the error hooks,
	// which get no response, need it as much as the post-response hooks do.
	// The proxy fills it; a hook only reads it.
	Timing ExchangeTiming
}

// ProxyResponse encapsulates the response before sending it to the client.
type ProxyResponse struct {
	StatusCode int
	Body       any // will be serialized to JSON in OpenAI format
	Headers    http.Header
	TokensUsed *TokenUsage // filled after the LLM call

	// FinishReason is why the model stopped, as the client was told: the
	// reason the provider reported, or the one the proxy inferred from the
	// answer when it reported none (tool_calls or stop). It is empty for an
	// interrupted stream, whose client was told no reason or a made-up one,
	// and for the responses that have none, embeddings and decisions.
	FinishReason llm.FinishReason

	// Interruption describes how a streamed response ended when it did not end
	// normally. It is nil for a completed stream and for every non-streamed
	// response. Post-response hooks receive the response either way: the request
	// was made, the tokens the provider produced before the interruption were
	// billed to the platform and delivered to the client, so they still have to
	// be accounted for. Whether TokensUsed holds those tokens depends on the
	// provider — see StreamInterruption.PartialUsage.
	Interruption *StreamInterruption
}

// StreamInterruptionCause tells apart the ways a streamed response stops early.
// They are not symmetric: an upstream failure and a failed write are faults,
// a client hangup is ordinary traffic, and a truncated stream is a provider
// going silent.
type StreamInterruptionCause string

const (
	// StreamInterruptionUpstream means the provider itself failed mid-stream,
	// after chunks had already reached the client. The error is forwarded to the
	// client as an SSE error event and carried in StreamInterruption.Err.
	StreamInterruptionUpstream StreamInterruptionCause = "upstream_error"
	// StreamInterruptionClientGone means writing to the client failed — a closed
	// tab, an aborted request, a reverse proxy timing out. The upstream stream is
	// abandoned at that point.
	StreamInterruptionClientGone StreamInterruptionCause = "client_gone"
	// StreamInterruptionWriteFailed means writing the response failed for a
	// reason that is not the client going away — a wrapped writer with a local
	// I/O error, an encoder refusing a payload. Unlike a hangup it is a server
	// fault, and accounting or alerting should treat it as one.
	StreamInterruptionWriteFailed StreamInterruptionCause = "write_failed"
	// StreamInterruptionTruncated means the provider closed the stream without
	// ever signalling completion and without reporting an error. The client is
	// sent the normal closing events all the same — a provider ending a
	// legitimate response without a terminal chunk is not a protocol error, and
	// an error event would let the client retry a response it fully received —
	// so this cause is for accounting: what the exchange cost is unknown,
	// PartialUsage says so, and an upstream connection dropped cleanly looks
	// exactly like this. An upstream that goes silent without closing its
	// channel is a different matter and is not detected here: the read loop has
	// no inactivity deadline, because no timeout distinguishes a stalled
	// provider from a long, legitimate generation.
	StreamInterruptionTruncated StreamInterruptionCause = "stream_truncated"
)

// StreamInterruption records why a streamed response stopped before the
// provider signalled completion.
type StreamInterruption struct {
	Cause StreamInterruptionCause
	// Err is the underlying error: the provider error for
	// StreamInterruptionUpstream, the failed write for
	// StreamInterruptionClientGone and StreamInterruptionWriteFailed, the
	// cancellation the provider reported when a hangup travelled back as a
	// chunk error, and a plain "ended before completion" for
	// StreamInterruptionTruncated.
	Err error
	// ChunksEmitted is how many content chunks were written to the client
	// before the interruption, the first one included; error and closing events
	// are not counted. It is the only measure of the volume produced that is
	// always available — see PartialUsage.
	ChunksEmitted int
	// TerminalEventUndelivered marks an exchange whose last SSE event never
	// reached the client: the error event of an upstream failure, or the
	// closing events of a stream that ended otherwise. It records a write that
	// actually failed, so it is false when the client left in a way the proxy
	// never had to write through — a cancellation reported by the provider
	// itself, for one. Cause keeps saying what stopped the stream — an upstream
	// failure stays
	// StreamInterruptionUpstream even when the client had gone away too — and
	// this says the client was not there to read how it ended.
	TerminalEventUndelivered bool
	// PartialUsage reports whether ProxyResponse.TokensUsed holds counts the
	// provider actually published before the interruption.
	//
	// It is false far more often than one would hope: most providers only
	// report usage in the final chunk of a stream, which by definition never
	// arrives here. Anthropic publishes the input tokens in message_start and
	// the output tokens as the stream runs, so its counts are real; the
	// OpenAI-compatible providers usually report nothing until the end, and
	// TokensUsed is then entirely zero. A hook must check this flag before
	// charging an interrupted stream: a zeroed TokensUsed means "unknown", not
	// "free". ChunksEmitted remains as a volume proxy.
	PartialUsage bool
}

type TokenUsage struct {
	PromptTokens        int
	CompletionTokens    int
	TotalTokens         int
	CachedTokens        int
	CacheCreationTokens int
	Cost                *float64 // provider-reported cost, nil if not available
	CostCurrency        string
}

// tokenUsageOf returns the token usage of a completion, with the counters and
// the cost only some providers report.
func tokenUsageOf(usage llm.ChatCompletionUsage) *TokenUsage {
	tokens := &TokenUsage{
		PromptTokens:     int(usage.PromptTokens()),
		CompletionTokens: int(usage.CompletionTokens()),
		TotalTokens:      int(usage.TotalTokens()),
	}
	if cu, ok := usage.(interface{ CachedTokens() int64 }); ok {
		tokens.CachedTokens = int(cu.CachedTokens())
	}
	if cc, ok := usage.(llm.CacheCreationReportingUsage); ok {
		tokens.CacheCreationTokens = int(cc.CacheCreationTokens())
	}
	if cr, ok := usage.(llm.CostReportingUsage); ok {
		if amount, currency, ok := cr.Cost(); ok {
			tokens.Cost = &amount
			tokens.CostCurrency = currency
		}
	}
	return tokens
}
