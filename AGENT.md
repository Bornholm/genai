# AGENT.md

This file provides guidance for AI coding agents working on this repository.

## Commands

```bash
# Build the CLI binary
make build
# Output: bin/genai

# Run all tests
go test ./...

# Run a single test
go test ./agent/loop/... -run TestHandler_SimpleCompletion

# Run tests with verbose output
go test -v ./agent/...

# Build with CGO disabled (as Makefile does)
CGO_ENABLED=0 go build -o bin/genai ./cmd/genai
```

## Architecture

GenAI is a Go library (`github.com/bornholm/genai`) that provides a unified interface for multiple AI providers, plus a ReAct agent framework and an A2A (Agent-to-Agent) protocol implementation.

### Core LLM Layer (`llm/`)

The `llm.Client` interface composes four sub-interfaces: `ChatCompletionClient`, `ChatCompletionStreamingClient`, `EmbeddingsClient`, and `TranscriptionClient`. Key types:

- `llm.Tool` / `llm.FuncTool` — tool definition and execution
- `llm.Attachment` — multimodal content (images, audio, video, documents)
- `llm.JSONSchema` — builder for JSON schema parameter definitions
- `llm.TranscriptionClient` — audio transcription (speech-to-text); audio is passed as `[]byte`, format auto-detected via `llm.DetectAudioFormat`
- `llm.ImageGenerationClient` / `llm.DecisionClient` / `llm.DiscoveryClient` — optional capabilities, deliberately **not** members of `llm.Client` (adding a method there breaks every implementation). Callers reach them with a type assertion on the client returned by `provider.Create`.
- `llm.Questions` / `llm.NoulQuestion`, `llm.ChoiceQuestion`, `llm.ScoreQuestion` — typed questions for `DecisionClient`, answered by `llm.NoulAnswer`, `llm.ChoiceAnswer`, `llm.ScoreAnswer`; retrieve one with `llm.AnswerOf[llm.NoulAnswer](response, id)`

### Provider System (`llm/provider/`)

Providers register themselves via `init()` functions using `provider.RegisterChatCompletion(name, factory)`, `provider.RegisterEmbeddings(name, factory)`, `provider.RegisterTranscription(name, factory)`, `provider.RegisterImageGeneration(name, factory)`, `provider.RegisterDecision(name, factory)` and `provider.RegisterDiscovery(name, factory)`. The global registry creates clients via `provider.Create(ctx, opts...)`.

Import `_ "github.com/bornholm/genai/llm/provider/all"` to load all providers at once, plus the plugin fallback. Supported providers: `openai`, `openai-responses` (OpenAI Responses API, spoken by hand: the pinned openai-go predates its encrypted reasoning), `anthropic` (native Messages API through the official SDK), `gemini` (Gemini API, `generateContent`, spoken by hand), `openrouter`, `ollama`, `mistral`, `typesafe`. `llm/provider/internal/sse` reads the event streams of the hand-written providers. Transcription is supported by `openai`, `mistral` (Voxtral, reuses the openai client) and `openrouter`. Model discovery (`llm.DiscoveryClient`, the provider's model list with whatever limits it reports) is supported by `openai`, `openai-responses` and `mistral` (`GET /models`, a single page: the route is not paginated), `gemini` (`GET /models`, paginated), `anthropic` (`GET /v1/models`, paginated) and `openrouter` (`GET /models`, with context and output limits); it ignores the configured model. Decisions are supported by `typesafe` (native `POST {base}/systemone`) and `openrouter` (`POST /api/alpha/decisions`, which speaks the same payload and reuses the typesafe client).

Each provider's `ClientOptions` requires `Provider`, `BaseURL`, `Model`, and optionally `APIKey`. Environment variable prefixes: `CHAT_COMPLETION_PROVIDER`, `CHAT_COMPLETION_BASE_URL`, `EMBEDDINGS_*`, `TRANSCRIPTION_*`, `IMAGE_GENERATION_*`, `DECISION_*`, `DISCOVERY_*`, etc.

`provider.CommonOptions` also carries `Headers` (`HEADERS`, fixed headers that replace the SDK's own), `SessionHeader` (`SESSION_HEADER`, the header that carries the `SessionID` chat completion option) and `Transport` (set in code only: a function wrapping the HTTP transport, to instrument the calls; it does not reach a provider served by a plugin). A factory takes them into account by building its HTTP client with `opts.HTTPClient(base)`; every built-in provider does: `openai`, `mistral`, `anthropic` (including the Messages relay), `openai-responses`, `gemini`, `openrouter`, `minimax` and `typesafe`. The session ID travels on the context (`llm.ContextWithSessionID`), which `provider.Client` sets from the chat completion options.

### Resilience Wrappers (`llm/circuitbreaker/`, `llm/ratelimit/`, `llm/retry/`)

Wrap any `llm.Client` with circuit breaker, rate limiting, or retry logic — these implement the four interfaces of `llm.Client`, the Messages relay and `DecisionClient`. A decorator has a `RelayMessages` and a `Decision` method whatever it wraps, so it reports on the wrapped client through `SupportsMessagesRelay()` and `SupportsDecision()`: check a capability with `llm.SupportsMessagesRelay` / `llm.SupportsDecision`, never a bare type assertion, and delegate with `llm.RelayMessages` / `llm.Decide`. `ImageGenerationClient` and `DiscoveryClient` do not survive the wrapping: assert them on the client returned by `provider.Create`, before wrapping it.

### Agent Framework (`agent/`, `agent/loop/`)

The ReAct agent loop lives in `agent/loop/`. The main entry point is `loop.NewHandler(opts...)` which returns an `agent.Handler`. Key options:

- `loop.WithClient(client)` — the LLM client to use
- `loop.WithTools(tools...)` — tools available to the agent
- `loop.WithSystemPrompt(prompt)` — system prompt
- `loop.WithMaxIterations(n)` — iteration budget
- `loop.WithMaxTokens(n)` — context window limit (uses middle-out truncation)
- `loop.WithMaxToolResultTokens(n)` — truncate individual tool outputs
- `loop.WithForcePlanningStep(bool)` — enable/disable planning phase
- `loop.WithApprovalRequiredTools(names...)` + `loop.WithApprovalFunc(fn)` — human-in-the-loop approval

The `agent.Runner` wraps a `Handler` with optional `Middleware` and runs it synchronously. Events are emitted via `EmitFunc` of type `func(agent.Event) error`. Event types: `EventTypeComplete`, `EventTypeToolCallStart`, `EventTypeToolCallDone`, `EventTypeTodoUpdated`, `EventTypeReasoning`, `EventTypeError`.

The agent automatically includes `TodoRead`/`TodoWrite` tools for task tracking and emits `EventTypeTodoUpdated` when the todo list changes.

### A2A Protocol (`a2a/`)

Implements Google's Agent-to-Agent protocol (JSON-RPC over HTTP). Key components:

- `a2a.Client` — client for calling remote agents (tasks/send, tasks/sendSubscribe, tasks/get, tasks/cancel)
- `a2a.TaskHandler` interface — implement to serve an agent over A2A
- `a2a.AgentCard` — served at `/.well-known/agent.json` for discovery
- `a2a.DynamicToolRegistry` — runtime add/remove tools (used for A2A-discovered agents)
- `a2a/discovery/` — mDNS-based agent discovery via `discovery.NewWatcher`

Remote agents are exposed as `llm.Tool` instances via `a2a.NewRemoteAgentTool(name, description, url)`.

### MCP Integration (`mcp/`)

`mcp.Client` interface with `stdio` and `http` implementations. Converts MCP server tools into `[]llm.Tool` via `GetTools(ctx)`.

### Document Extraction (`extract/`)

Parallel to the LLM layer: `extract.Client` interface with provider registry and resilience wrappers. Supports Mistral and Marker providers.

### CLI (`cmd/genai/`, `internal/command/`)

Built with `urfave/cli/v2`. Top-level commands: `llm` (chat, embeddings), `agent` (do, a2a). The `agent do` command is the primary way to run an agent from the CLI with full MCP tool integration and A2A discovery.

### Provider Plugins (`llm/provider/plugin/`, `plugin/sdk/`, `plugins/`)

Providers can also be external binaries served over hashicorp/go-plugin (gRPC). Importing `llm/provider/plugin`, which `llm/provider/all/plugin` does and the CLI imports, registers a registry fallback: an unknown provider name is resolved to a `genai-provider-<name>` binary in `GENAI_PLUGIN_DIR` / `--plugin-dir`, and only there. The PATH is never searched, and `provider/all` alone stays free of go-plugin and gRPC. Every environment variable under the provider prefix (`GENAI_CHAT_COMPLETION_<NAME>_*`) is forwarded to the plugin. Plugins can serve chat completion, embeddings and transcription (`CAPABILITY_TRANSCRIPTION = 3`; 4 and 5 are kept for image generation and decisions). Transcription is one unary call: the audio travels as raw bytes with the format the caller gave (empty is detected by the plugin), an unset temperature stays unset, `AudioSeconds` and the cost survive, and audio over `protocol.MaxMessageSize` fails with `codec.ErrMessageTooLarge`.

- `llm/provider/plugin/proto/` — the `.proto` and generated code (`make proto`, generated files are committed)
- `llm/provider/plugin/codec/` — conversions between `llm` types and the wire form, shared by host and plugins; typed errors survive the round trip so `retry` keeps working
- `plugin/sdk/` — **separate Go module** (`github.com/bornholm/genai/plugin/sdk`) used to write plugins: `sdk.Serve(sdk.Config{...})` with factories returning ordinary `llm` clients
- `plugin/testplugins/` — separate module holding the plugin binaries the tests build, so the SDK does not carry their dependencies
- `plugins/yzma/` — separate module holding the yzma provider (llama.cpp bindings) and its plugin binary; `make build-plugins`

The repository is a Go workspace (`go.work`) with four modules. In workspace mode `go test ./...` from the root covers the root module only, so the Makefile and the CI list the others explicitly: `go test ./... ./plugin/sdk/... ./plugins/yzma/...`. `make test-sdk-standalone` checks that `plugin/sdk` still builds outside the workspace, against the root module of the tree (a `replace` in a temporary copy of its `go.mod`, `.github/scripts/check-sdk-standalone.sh`), so a change touching both modules passes; it still fails when the sdk's committed `go.mod` lacks a direct requirement its code needs. `make test-sdk-published` checks it against the root version its `go.mod` requires, as a plugin author consumes it; the `sdk-release` workflow runs it on `plugin/sdk/v*` tags. To publish an sdk that needs new root code: tag the root, bump the `require` in `plugin/sdk/go.mod`, then tag `plugin/sdk/vX`.

### Adding a New Provider

1. Create package under `llm/provider/<name>/`
2. Register in `init()` via `provider.RegisterChatCompletion` and/or `provider.RegisterEmbeddings`
3. Add import to `llm/provider/all/import.go`
