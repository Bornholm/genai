package plugin

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/bornholm/genai/llm"
)

// TestOpenRouterImageGeneration generates a real image through the
// openrouter provider wrapped in a plugin. It runs only with an API key:
//
//	OPENROUTER_API_KEY=sk-or-... \
//	OPENROUTER_IMAGE_MODEL=google/gemini-2.5-flash-image \
//	OPENROUTER_IMAGE_OUTPUT=/tmp/plugin-image \
//	go test ./llm/provider/plugin/ -run TestOpenRouterImageGeneration -v
//
// OPENROUTER_IMAGE_OUTPUT, when set, is the path prefix the images are
// written to, so that they can be looked at.
func TestOpenRouterImageGeneration(t *testing.T) {
	apiKey := os.Getenv("OPENROUTER_API_KEY")
	if apiKey == "" {
		t.Skip("OPENROUTER_API_KEY not set")
	}
	model := os.Getenv("OPENROUTER_IMAGE_MODEL")
	if model == "" {
		model = "google/gemini-2.5-flash-image"
	}

	binary := filepath.Join(t.TempDir(), "genai-provider-openrouter-plugin")
	build := exec.Command("go", "build", "-o", binary, "./openrouterplugin")
	build.Dir = filepath.Join("..", "..", "..", "plugin", "testplugins")
	build.Stderr = os.Stderr
	if err := build.Run(); err != nil {
		t.Fatalf("could not build openrouter plugin: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()

	client, err := NewImageGenerationClient(ctx, binary, map[string]string{"API_KEY": apiKey, "MODEL": model})
	if err != nil {
		t.Fatalf("could not configure image generation client: %+v", err)
	}
	defer client.Process().Kill()
	defer client.Close()

	res, err := client.ImageGeneration(ctx, "A small red fox sitting in the snow, watercolor", llm.WithImageAspectRatio("1:1"))
	if err != nil {
		t.Fatalf("image generation failed: %+v", err)
	}
	if len(res.Images()) == 0 {
		t.Fatal("no image returned")
	}

	for i, image := range res.Images() {
		t.Logf("image %d: %d bytes, %s, revised prompt %q", i, len(image.Data()), image.MediaType(), image.RevisedPrompt())
		if len(image.Data()) == 0 {
			t.Errorf("image %d is empty", i)
		}
		if detected := llm.DetectImageMediaType(image.Data()); detected == "" {
			t.Errorf("image %d: bytes are not a known image format", i)
		}
		if prefix := os.Getenv("OPENROUTER_IMAGE_OUTPUT"); prefix != "" {
			path := prefix + "-" + string(rune('0'+i)) + extension(image.MediaType())
			if err := os.WriteFile(path, image.Data(), 0o644); err != nil {
				t.Errorf("could not write %s: %v", path, err)
			} else {
				t.Logf("image %d written to %s", i, path)
			}
		}
	}

	if usage := res.Usage(); usage != nil {
		t.Logf("usage: %d in, %d out, %d total", usage.InputTokens(), usage.OutputTokens(), usage.TotalTokens())
		if cr, ok := usage.(llm.CostReportingUsage); ok {
			if amount, currency, ok := cr.Cost(); ok {
				t.Logf("cost: %f %s", amount, currency)
			}
		}
	}
}

func extension(mediaType string) string {
	switch mediaType {
	case "image/jpeg":
		return ".jpg"
	case "image/webp":
		return ".webp"
	case "image/gif":
		return ".gif"
	default:
		return ".png"
	}
}
