package plugin

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/conformance"
	"github.com/bornholm/genai/llm/provider"
)

// TestOpenRouterTranscription runs the transcription part of the conformance
// suite against the openrouter provider wrapped in a plugin, so that real
// audio crosses the process boundary. It runs only with an API key:
//
//	CONFORMANCE_OPENROUTER_API_KEY=sk-or-... \
//	go test ./llm/provider/plugin/ -run TestOpenRouterTranscription -v
//
// CONFORMANCE_OPENROUTER_TRANSCRIPTION_MODEL overrides the model, as in the
// in-process conformance test of the openrouter provider.
//
// The Show subtest prints the transcript, its language, duration and cost.
// It transcribes OPENROUTER_TRANSCRIPTION_AUDIO when set (any file
// llm.DetectAudioFormat recognises), the conformance "hello world" otherwise,
// and writes the text to OPENROUTER_TRANSCRIPTION_OUTPUT when set.
func TestOpenRouterTranscription(t *testing.T) {
	apiKey := os.Getenv("CONFORMANCE_OPENROUTER_API_KEY")
	if apiKey == "" {
		t.Skip("CONFORMANCE_OPENROUTER_API_KEY not set")
	}
	model := os.Getenv("CONFORMANCE_OPENROUTER_TRANSCRIPTION_MODEL")
	if model == "" {
		model = "openai/whisper-1"
	}

	binary := filepath.Join(t.TempDir(), "genai-provider-openrouter-plugin")
	build := exec.Command("go", "build", "-o", binary, "./openrouterplugin")
	build.Dir = filepath.Join("..", "..", "..", "plugin", "testplugins")
	build.Stderr = os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("could not build openrouter plugin: %v", err)
	}

	transcription, err := NewTranscriptionClient(context.Background(), binary, map[string]string{"API_KEY": apiKey, "MODEL": model})
	if err != nil {
		t.Fatalf("could not configure transcription client: %+v", err)
	}
	defer transcription.Process().Kill()
	defer transcription.Close()

	conformance.New(provider.NewClient(nil, nil, transcription),
		conformance.WithFeatures(conformance.FeatureTranscription),
	).Run(t)

	t.Run("Show", func(t *testing.T) {
		path := os.Getenv("OPENROUTER_TRANSCRIPTION_AUDIO")
		if path == "" {
			path = filepath.Join("..", "..", "conformance", "testdata", "hello_world.mp3")
		}
		audio, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("could not read audio: %v", err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
		defer cancel()
		res, err := transcription.Transcription(ctx, audio)
		if err != nil {
			t.Fatalf("transcription failed: %+v", err)
		}

		t.Logf("audio: %s (%d bytes, %s)", path, len(audio), llm.DetectAudioFormat(audio))
		t.Logf("language: %q", res.Language())
		t.Logf("transcript: %s", res.Text())
		if usage := res.Usage(); usage != nil {
			t.Logf("usage: %d in, %d out, %d total, %gs of audio", usage.InputTokens(), usage.OutputTokens(), usage.TotalTokens(), usage.AudioSeconds())
			if cr, ok := usage.(llm.CostReportingUsage); ok {
				if amount, currency, ok := cr.Cost(); ok {
					t.Logf("cost: %f %s", amount, currency)
				}
			}
		}

		if output := os.Getenv("OPENROUTER_TRANSCRIPTION_OUTPUT"); output != "" {
			if err := os.WriteFile(output, []byte(res.Text()+"\n"), 0o644); err != nil {
				t.Fatalf("could not write %s: %v", output, err)
			}
			t.Logf("transcript written to %s", output)
		}
	})
}
