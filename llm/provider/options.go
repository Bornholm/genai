package provider

import (
	"net/http"

	"github.com/pkg/errors"
)

// ClientOptions sert uniquement à identifier le provider actif (passe 1 de env.With).
type ClientOptions struct {
	Provider Name `env:"PROVIDER"`
}

// CommonOptions contient les options HTTP communes embeddables dans les structs provider.
// Avec caarlos0/env, les champs d'une struct embeddée héritent du préfixe courant.
type CommonOptions struct {
	Model   string `env:"MODEL"`
	BaseURL string `env:"BASE_URL"`
	APIKey  string `env:"API_KEY"`

	// Headers are added to every request the provider sends, replacing the
	// SDK's own (User-Agent included). From the environment:
	// "Name:value,Other-Name:value", so a value cannot hold a comma.
	Headers map[string]string `env:"HEADERS"`

	// SessionHeader names the header that carries the session ID of the
	// conversation (llm.WithSessionID), for gateways that route on it, such
	// as x-opencode-session on OpenCode Go. Empty sends no session header.
	SessionHeader string `env:"SESSION_HEADER"`

	// Transport wraps the transport of every request the provider sends,
	// to instrument it (an OpenTelemetry otelhttp transport, for instance).
	// It receives the transport the provider would use, and returns the one
	// to use instead; a nil result keeps the one it received. Not read from
	// the environment, a function cannot be: it applies to the providers of
	// this process only, not to one served by a plugin, which instruments
	// its own calls.
	Transport func(http.RoundTripper) http.RoundTripper `env:"-"`
}

// ResolvedClientOptions transporte le provider identifié et ses options spécifiques
// entre env.With et Registry.Create.
type ResolvedClientOptions struct {
	Provider Name
	Specific any // *T : pointeur vers struct d'options du provider
}

// Options regroupe les options résolues pour chat completion, embeddings et transcription.
type Options struct {
	ChatCompletion  *ResolvedClientOptions
	Embeddings      *ResolvedClientOptions
	Transcription   *ResolvedClientOptions
	ImageGeneration *ResolvedClientOptions
	Decision        *ResolvedClientOptions
	Discovery       *ResolvedClientOptions
}

// Validator est une interface optionnelle que les structs d'options peuvent implémenter.
// Registry.Create appelle Validate() avant de passer les options à la factory.
type Validator interface {
	Validate() error
}

// OptionFunc est une fonction qui configure Options.
type OptionFunc func(opts *Options) error

// NewOptions applique les OptionFunc et retourne les options résultantes.
func NewOptions(funcs ...OptionFunc) (*Options, error) {
	opts := &Options{}
	for _, fn := range funcs {
		if err := fn(opts); err != nil {
			return nil, errors.WithStack(err)
		}
	}
	return opts, nil
}

// WithChatCompletion returns an OptionFunc that configures chat completion
// options for a specific provider. The opts value is copied to ensure
// immutability of the original.
//
// Example:
//
//	client, err := provider.Create(ctx,
//	    provider.WithChatCompletion("openai", openai.Options{
//	        Model:  "gpt-4o",
//	        APIKey: "sk-...",
//	    }),
//	)
func WithChatCompletion[T any](name Name, opts T) OptionFunc {
	return func(o *Options) error {
		o.ChatCompletion = &ResolvedClientOptions{
			Provider: name,
			Specific: &opts,
		}
		return nil
	}
}

// WithEmbeddings returns an OptionFunc that configures embeddings
// options for a specific provider. The opts value is copied to ensure
// immutability of the original.
//
// Example:
//
//	client, err := provider.Create(ctx,
//	    provider.WithEmbeddings("openai", openai.Options{
//	        Model: "text-embedding-3-small",
//	    }),
//	)
func WithEmbeddings[T any](name Name, opts T) OptionFunc {
	return func(o *Options) error {
		o.Embeddings = &ResolvedClientOptions{
			Provider: name,
			Specific: &opts,
		}
		return nil
	}
}

// WithTranscription returns an OptionFunc that configures transcription
// options for a specific provider. The opts value is copied to ensure
// immutability of the original.
//
// Example:
//
//	client, err := provider.Create(ctx,
//	    provider.WithTranscription("openai", openai.Options{
//	        Model: "whisper-1",
//	    }),
//	)
func WithTranscription[T any](name Name, opts T) OptionFunc {
	return func(o *Options) error {
		o.Transcription = &ResolvedClientOptions{
			Provider: name,
			Specific: &opts,
		}
		return nil
	}
}

// WithImageGeneration returns an OptionFunc that configures image generation
// options for a specific provider. The opts value is copied to ensure
// immutability of the original.
//
// Example:
//
//	client, err := provider.Create(ctx,
//	    provider.WithImageGeneration("openai", openai.Options{
//	        Model: "gpt-image-1",
//	    }),
//	)
func WithImageGeneration[T any](name Name, opts T) OptionFunc {
	return func(o *Options) error {
		o.ImageGeneration = &ResolvedClientOptions{
			Provider: name,
			Specific: &opts,
		}
		return nil
	}
}

// WithDecision returns an OptionFunc that configures decision options for a
// specific provider. The opts value is copied to ensure immutability of the
// original.
//
// Example:
//
//	client, err := provider.Create(ctx,
//	    provider.WithDecision("typesafe", typesafe.Options{
//	        Model: "jev-latest",
//	    }),
//	)
func WithDecision[T any](name Name, opts T) OptionFunc {
	return func(o *Options) error {
		o.Decision = &ResolvedClientOptions{
			Provider: name,
			Specific: &opts,
		}
		return nil
	}
}

// WithDiscovery returns an OptionFunc that configures model discovery options
// for a specific provider. Discovery ignores the model of the options. The
// opts value is copied to ensure immutability of the original.
//
// Example:
//
//	client, err := provider.Create(ctx,
//	    provider.WithDiscovery("openai", openai.Options{
//	        CommonOptions: provider.CommonOptions{APIKey: "sk-..."},
//	    }),
//	)
func WithDiscovery[T any](name Name, opts T) OptionFunc {
	return func(o *Options) error {
		o.Discovery = &ResolvedClientOptions{
			Provider: name,
			Specific: &opts,
		}
		return nil
	}
}
