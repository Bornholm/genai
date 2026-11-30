package plugin

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/bornholm/genai/llm/provider/env"
)

// wavHeader is enough for llm.DetectAudioFormat to recognise a WAV file.
var wavHeader = []byte("RIFF\x24\x00\x00\x00WAVEfmt ")

func newTestTranscriptionClient(t *testing.T, options map[string]string) *TranscriptionClient {
	t.Helper()
	client, err := NewTranscriptionClient(context.Background(), testPluginPath, options)
	if err != nil {
		t.Fatalf("could not configure transcription client: %+v", err)
	}
	return client
}

func TestTranscription(t *testing.T) {
	client := newTestTranscriptionClient(t, map[string]string{"MODEL": "whisper"})

	res, err := client.Transcription(context.Background(), wavHeader,
		llm.WithAudioFormat(llm.AudioFormatMP3),
		llm.WithTranscriptionLanguage("fr"),
		llm.WithTranscriptionPrompt("a meeting"),
		llm.WithTranscriptionTemperature(0.2),
	)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if want := "transcript(whisper): 16 bytes|mp3|fr|a meeting|0.2"; res.Text() != want {
		t.Errorf("audio or options changed on the way: %q", res.Text())
	}
	if res.Language() != "fr" {
		t.Errorf("unexpected language %q", res.Language())
	}

	usage := res.Usage()
	if usage == nil || usage.OutputTokens() != 7 || usage.TotalTokens() != 7 || usage.AudioSeconds() != 12.5 {
		t.Fatalf("unexpected usage %#v", usage)
	}
	cr, ok := usage.(llm.CostReportingUsage)
	if !ok {
		t.Fatal("expected the usage to report a cost")
	}
	if amount, currency, ok := cr.Cost(); !ok || amount != 0.002 || currency != "USD" {
		t.Errorf("cost lost on the way: %v %q %v", amount, currency, ok)
	}
}

// Unset options must stay unset: a temperature of 0 is an explicit choice,
// and the format is detected by the plugin, not guessed by the host.
func TestTranscriptionDefaults(t *testing.T) {
	client := newTestTranscriptionClient(t, nil)

	res, err := client.Transcription(context.Background(), wavHeader)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if want := "transcript(): 16 bytes|wav|||unset"; res.Text() != want {
		t.Errorf("unset options should stay unset: %q", res.Text())
	}
	if res.Language() != "en" {
		t.Errorf("unexpected detected language %q", res.Language())
	}

	res, err = client.Transcription(context.Background(), wavHeader, llm.WithTranscriptionTemperature(0))
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if !strings.HasSuffix(res.Text(), "|0") {
		t.Errorf("an explicit zero temperature should arrive as 0: %q", res.Text())
	}
}

func TestTranscriptionUsageStaysNil(t *testing.T) {
	client := newTestTranscriptionClient(t, map[string]string{"NO_USAGE": "true"})

	res, err := client.Transcription(context.Background(), wavHeader)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if res.Usage() != nil {
		t.Errorf("expected a nil usage, got %#v", res.Usage())
	}
}

func TestTranscriptionRateLimitIsRetryable(t *testing.T) {
	client := newTestTranscriptionClient(t, map[string]string{"FAIL_WITH": "rate_limit"})

	_, err := client.Transcription(context.Background(), wavHeader)
	if err == nil {
		t.Fatal("expected an error")
	}
	if !llm.IsRetryable(err) {
		t.Errorf("expected a retryable error, got %+v", err)
	}
	var httpErr *llm.HTTPError
	if !errors.As(err, &httpErr) || httpErr.StatusCode != 429 {
		t.Errorf("expected the http error to survive, got %+v", err)
	}
}

func TestTranscriptionCloseReleasesClient(t *testing.T) {
	client := newTestTranscriptionClient(t, nil)
	if err := client.Close(); err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if _, err := client.Transcription(context.Background(), wavHeader); !errors.Is(err, llm.ErrUnavailable) {
		t.Errorf("expected ErrUnavailable after Close, got %v", err)
	}
}

func TestTranscriptionSurvivesPluginDeath(t *testing.T) {
	client := newTestTranscriptionClient(t, nil)
	client.Process().Kill()

	// The call that sees the dead process fails; the next one reconfigures.
	_, _ = client.Transcription(context.Background(), wavHeader)
	if _, err := client.Transcription(context.Background(), wavHeader); err != nil {
		t.Fatalf("expected the client to reconfigure on a fresh process, got %+v", err)
	}
}

func TestTranscriptionRegistryFallbackFromEnv(t *testing.T) {
	t.Setenv("PLUGTR_CHAT_COMPLETION_PROVIDER", "test")
	t.Setenv("PLUGTR_TRANSCRIPTION_PROVIDER", "test")
	t.Setenv("PLUGTR_TRANSCRIPTION_TEST_MODEL", "from-env")

	client, err := provider.Create(context.Background(), env.With("PLUGTR_"))
	if err != nil {
		t.Fatalf("could not create client: %+v", err)
	}

	// Transcription is part of llm.Client: no type assertion needed.
	res, err := client.Transcription(context.Background(), wavHeader)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if !strings.HasPrefix(res.Text(), "transcript(from-env):") {
		t.Errorf("options did not reach the plugin: %q", res.Text())
	}

	if closer, ok := client.(interface{ Close() error }); ok {
		if err := closer.Close(); err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
	}
	if _, err := client.Transcription(context.Background(), wavHeader); !errors.Is(err, llm.ErrUnavailable) {
		t.Errorf("expected ErrUnavailable after Close, got %v", err)
	}
}

func TestTranscriptionRegistryFallbackProgrammatic(t *testing.T) {
	client, err := provider.Create(context.Background(),
		provider.WithChatCompletion(provider.Name("test"), NewOptions("test", nil)),
		provider.WithTranscription(provider.Name("test"), NewOptions("test", map[string]string{"MODEL": "prog"})),
	)
	if err != nil {
		t.Fatalf("could not create client: %+v", err)
	}
	res, err := client.Transcription(context.Background(), wavHeader)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if !strings.HasPrefix(res.Text(), "transcript(prog):") {
		t.Errorf("options did not reach the plugin: %q", res.Text())
	}
}
