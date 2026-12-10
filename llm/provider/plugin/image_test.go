package plugin

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/bornholm/genai/llm"
	"github.com/bornholm/genai/llm/provider"
	"github.com/bornholm/genai/llm/provider/env"
	"github.com/bornholm/genai/llm/provider/plugin/codec"
)

func newTestImageClient(t *testing.T, options map[string]string) *ImageGenerationClient {
	t.Helper()
	client, err := NewImageGenerationClient(context.Background(), testPluginPath, options)
	if err != nil {
		t.Fatalf("could not configure image generation client: %+v", err)
	}
	return client
}

func TestImageGeneration(t *testing.T) {
	client := newTestImageClient(t, map[string]string{"MODEL": "painter"})

	res, err := client.ImageGeneration(context.Background(), "a cat",
		llm.WithImageCount(2),
		llm.WithImageSize("1024x1024"),
		llm.WithImageAspectRatio("16:9"),
		llm.WithImageQuality("hd"),
	)
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}

	images := res.Images()
	if len(images) != 2 {
		t.Fatalf("expected 2 images, got %d", len(images))
	}
	for i, image := range images {
		if want := "\x89PNG\r\n\x1a\na cat#" + string(rune('0'+i)); string(image.Data()) != want {
			t.Errorf("image %d: bytes changed on the way: %q", i, image.Data())
		}
		if llm.DetectImageMediaType(image.Data()) != "image/png" || image.MediaType() != "image/png" {
			t.Errorf("image %d: unexpected media type %q", i, image.MediaType())
		}
		if image.RevisedPrompt() != "revised(painter): a cat|1024x1024|16:9|hd" {
			t.Errorf("image %d: options did not reach the plugin: %q", i, image.RevisedPrompt())
		}
	}

	usage := res.Usage()
	if usage == nil || usage.InputTokens() != 4 || usage.TotalTokens() != 4 {
		t.Fatalf("unexpected usage %#v", usage)
	}
	cr, ok := usage.(llm.CostReportingUsage)
	if !ok {
		t.Fatal("expected the usage to report a cost")
	}
	if amount, currency, ok := cr.Cost(); !ok || amount != 0.08 || currency != "USD" {
		t.Errorf("cost lost on the way: %v %q %v", amount, currency, ok)
	}
}

func TestImageGenerationDefaults(t *testing.T) {
	client := newTestImageClient(t, nil)

	res, err := client.ImageGeneration(context.Background(), "a dog")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(res.Images()) != 1 {
		t.Fatalf("zero count should mean one image, got %d", len(res.Images()))
	}
	if got := res.Images()[0].RevisedPrompt(); got != "revised(): a dog|||" {
		t.Errorf("unset options should stay unset: %q", got)
	}
}

func TestImageGenerationUsageStaysNil(t *testing.T) {
	client := newTestImageClient(t, map[string]string{"NO_USAGE": "true"})

	res, err := client.ImageGeneration(context.Background(), "a cat")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if res.Usage() != nil {
		t.Errorf("expected a nil usage, got %#v", res.Usage())
	}
}

func TestImageGenerationRateLimitIsRetryable(t *testing.T) {
	client := newTestImageClient(t, map[string]string{"FAIL_WITH": "rate_limit"})

	_, err := client.ImageGeneration(context.Background(), "a cat")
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

func TestImageGenerationCloseReleasesClient(t *testing.T) {
	client := newTestImageClient(t, nil)
	if err := client.Close(); err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if _, err := client.ImageGeneration(context.Background(), "a cat"); !errors.Is(err, llm.ErrUnavailable) {
		t.Errorf("expected ErrUnavailable after Close, got %v", err)
	}
}

func TestImageGenerationSurvivesPluginDeath(t *testing.T) {
	client := newTestImageClient(t, map[string]string{"MODEL": "phoenix"})
	first := client.Process()

	first.Kill()
	// Killing is asynchronous on the go-plugin side; wait for it to notice,
	// so that the call below is the one that finds the process dead.
	deadline := time.Now().Add(5 * time.Second)
	for !first.Exited() && time.Now().Before(deadline) {
		time.Sleep(20 * time.Millisecond)
	}
	if !first.Exited() {
		t.Fatal("process did not exit")
	}

	res, err := client.ImageGeneration(context.Background(), "a cat")
	if err != nil {
		t.Fatalf("expected the client to reconfigure on a fresh process, got %+v", err)
	}
	if images := res.Images(); len(images) != 1 || !strings.HasPrefix(images[0].RevisedPrompt(), "revised(phoenix):") {
		t.Errorf("options were not reapplied: %+v", images)
	}
	if client.Process() == first {
		t.Error("expected a new process")
	}
}

// An older plugin does not list the image generation capability: the host
// refuses it when configuring, before any call.
func TestImageGenerationUnsupportedByPlugin(t *testing.T) {
	_, err := NewImageGenerationClient(context.Background(), chatOnlyPluginPath, nil)
	if err == nil {
		t.Fatal("expected an error")
	}
	if !strings.Contains(err.Error(), `plugin "chatonly" does not support CAPABILITY_IMAGE_GENERATION`) {
		t.Errorf("unexpected error: %v", err)
	}

	// The same plugin still serves what it lists.
	chat, err := NewChatCompletionClient(context.Background(), chatOnlyPluginPath, nil)
	if err != nil {
		t.Fatalf("could not configure chat client: %+v", err)
	}
	defer chat.Close()
	res, err := chat.ChatCompletion(context.Background(), llm.WithMessages(llm.NewMessage(llm.RoleUser, "hi")))
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if res.Message().Content() != "chat only" {
		t.Errorf("unexpected response: %q", res.Message().Content())
	}
}

// Through the registry, the fallback claims the name for image generation,
// and provider.Create fails on the missing capability.
func TestImageGenerationUnsupportedByPluginFromRegistry(t *testing.T) {
	_, err := provider.Create(context.Background(),
		provider.WithChatCompletion(provider.Name("chatonly"), NewOptions("chatonly", nil)),
		provider.WithImageGeneration(provider.Name("chatonly"), NewOptions("chatonly", nil)),
	)
	if err == nil {
		t.Fatal("expected an error")
	}
	if !strings.Contains(err.Error(), "does not support CAPABILITY_IMAGE_GENERATION") {
		t.Errorf("unexpected error: %v", err)
	}
}

// A response past protocol.MaxMessageSize is refused by the plugin's gRPC
// server before it is sent. The host gets codec.ErrMessageTooLarge, which
// is not retryable: the same call would fail the same way.
func TestImageGenerationResponseTooLarge(t *testing.T) {
	client := newTestImageClient(t, map[string]string{"HUGE_IMAGE": "true"})

	_, err := client.ImageGeneration(context.Background(), "a cat")
	if err == nil {
		t.Fatal("expected an error")
	}
	if !errors.Is(err, codec.ErrMessageTooLarge) {
		t.Errorf("expected ErrMessageTooLarge, got %+v", err)
	}
	if errors.Is(err, llm.ErrRateLimit) || llm.IsRetryable(err) {
		t.Errorf("an oversized response must not be retryable, got %+v", err)
	}
}

// A nil image in a provider's response fails the call, rather than reaching
// the host as one image fewer than requested.
func TestImageGenerationNilImageFails(t *testing.T) {
	client := newTestImageClient(t, map[string]string{"NIL_IMAGE": "true"})

	_, err := client.ImageGeneration(context.Background(), "a cat", llm.WithImageCount(2))
	if err == nil {
		t.Fatal("expected an error")
	}
	if !strings.Contains(err.Error(), "image 1 of 2 is nil") {
		t.Errorf("unexpected error: %v", err)
	}
}

func TestImageGenerationSharesProcess(t *testing.T) {
	chat := newTestChatClient(t, nil)
	images := newTestImageClient(t, nil)
	if chat.Process() != images.Process() {
		t.Error("expected chat and image clients to share one process")
	}
}

func TestImageGenerationRegistryFallbackFromEnv(t *testing.T) {
	t.Setenv("PLUGIMG_CHAT_COMPLETION_PROVIDER", "test")
	t.Setenv("PLUGIMG_IMAGE_GENERATION_PROVIDER", "test")
	t.Setenv("PLUGIMG_IMAGE_GENERATION_TEST_MODEL", "from-env")

	client, err := provider.Create(context.Background(), env.With("PLUGIMG_"))
	if err != nil {
		t.Fatalf("could not create client: %+v", err)
	}

	generator, ok := client.(llm.ImageGenerationClient)
	if !ok {
		t.Fatal("expected the registry client to generate images")
	}
	res, err := generator.ImageGeneration(context.Background(), "a cat")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if len(res.Images()) != 1 || !strings.HasPrefix(res.Images()[0].RevisedPrompt(), "revised(from-env):") {
		t.Errorf("options did not reach the plugin: %#v", res.Images())
	}

	if closer, ok := client.(interface{ Close() error }); ok {
		if err := closer.Close(); err != nil {
			t.Fatalf("unexpected error: %+v", err)
		}
	}
	if _, err := generator.ImageGeneration(context.Background(), "a cat"); !errors.Is(err, llm.ErrUnavailable) {
		t.Errorf("expected ErrUnavailable after Close, got %v", err)
	}
}

func TestImageGenerationRegistryFallbackProgrammatic(t *testing.T) {
	client, err := provider.Create(context.Background(),
		provider.WithChatCompletion(provider.Name("test"), NewOptions("test", nil)),
		provider.WithImageGeneration(provider.Name("test"), NewOptions("test", map[string]string{"MODEL": "prog"})),
	)
	if err != nil {
		t.Fatalf("could not create client: %+v", err)
	}
	res, err := client.(llm.ImageGenerationClient).ImageGeneration(context.Background(), "a cat")
	if err != nil {
		t.Fatalf("unexpected error: %+v", err)
	}
	if got := res.Images()[0].RevisedPrompt(); !strings.HasPrefix(got, "revised(prog):") {
		t.Errorf("options did not reach the plugin: %q", got)
	}
}
