package sdk

import (
	"context"
	"testing"

	"github.com/bornholm/genai/llm"
	pluginv1 "github.com/bornholm/genai/llm/provider/plugin/proto/genai/plugin/v1"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type fakeImageClient struct {
	closes int
}

func (c *fakeImageClient) ImageGeneration(ctx context.Context, prompt string, funcs ...llm.ImageGenerationOptionFunc) (llm.ImageGenerationResponse, error) {
	return llm.NewImageGenerationResponse([]llm.GeneratedImage{llm.NewGeneratedImage([]byte(prompt), "image/png", "")}, nil), nil
}

func (c *fakeImageClient) Close() error {
	c.closes++
	return nil
}

// A plugin written before image generation was served keeps describing what
// it did, and refuses to configure an image generation client.
func TestPluginWithoutImageFactoryIsUnchanged(t *testing.T) {
	s := newTestServer(&fakeClient{})

	res, err := s.Describe(context.Background(), &pluginv1.DescribeRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.GetCapabilities()) != 1 || res.GetCapabilities()[0] != pluginv1.Capability_CAPABILITY_CHAT_COMPLETION {
		t.Errorf("unexpected capabilities %v", res.GetCapabilities())
	}
	if s.imageGenerationServer() != nil {
		t.Error("no image service should be registered without a factory")
	}

	_, err = s.Configure(context.Background(), &pluginv1.ConfigureRequest{Capability: pluginv1.Capability_CAPABILITY_IMAGE_GENERATION})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("expected Unimplemented, got %v", err)
	}
}

func TestImageGenerationClientLifecycle(t *testing.T) {
	client := &fakeImageClient{}
	s := newServer(Config{
		Name: "fake",
		ImageGeneration: func(ctx context.Context, opts Options) (llm.ImageGenerationClient, error) {
			return client, nil
		},
	})

	desc, err := s.Describe(context.Background(), &pluginv1.DescribeRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if len(desc.GetCapabilities()) != 1 || desc.GetCapabilities()[0] != pluginv1.Capability_CAPABILITY_IMAGE_GENERATION {
		t.Errorf("unexpected capabilities %v", desc.GetCapabilities())
	}

	conf, err := s.Configure(context.Background(), &pluginv1.ConfigureRequest{Capability: pluginv1.Capability_CAPABILITY_IMAGE_GENERATION})
	if err != nil {
		t.Fatal(err)
	}
	images := s.imageGenerationServer()
	res, err := images.ImageGeneration(context.Background(), &pluginv1.ImageGenerationRequest{ClientId: conf.GetClientId(), Prompt: "raw"})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.GetImages()) != 1 || string(res.GetImages()[0].GetData()) != "raw" || res.GetUsage() != nil {
		t.Errorf("unexpected response %v", res)
	}

	if _, err := s.Release(context.Background(), &pluginv1.ReleaseRequest{ClientId: conf.GetClientId()}); err != nil {
		t.Fatal(err)
	}
	if client.closes != 1 {
		t.Errorf("expected one close, got %d", client.closes)
	}
	_, err = images.ImageGeneration(context.Background(), &pluginv1.ImageGenerationRequest{ClientId: conf.GetClientId(), Prompt: "raw"})
	if status.Code(err) != codes.NotFound {
		t.Errorf("expected NotFound after release, got %v", err)
	}
}
