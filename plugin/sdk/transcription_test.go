package sdk

import (
	"context"
	"testing"

	"github.com/bornholm/genai/llm"
	pluginv1 "github.com/bornholm/genai/llm/provider/plugin/proto/genai/plugin/v1"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

type fakeTranscriptionClient struct {
	closes int
}

func (c *fakeTranscriptionClient) Transcription(ctx context.Context, audio []byte, funcs ...llm.TranscriptionOptionFunc) (llm.TranscriptionResponse, error) {
	return llm.NewTranscriptionResponse(string(audio), "", nil), nil
}

func (c *fakeTranscriptionClient) Close() error {
	c.closes++
	return nil
}

// A plugin written before transcription was served keeps describing what it
// did, and refuses to configure a transcription client.
func TestPluginWithoutTranscriptionFactoryIsUnchanged(t *testing.T) {
	s := newTestServer(&fakeClient{})

	res, err := s.Describe(context.Background(), &pluginv1.DescribeRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.GetCapabilities()) != 1 || res.GetCapabilities()[0] != pluginv1.Capability_CAPABILITY_CHAT_COMPLETION {
		t.Errorf("unexpected capabilities %v", res.GetCapabilities())
	}
	if s.transcriptionServer() != nil {
		t.Error("no transcription service should be registered without a factory")
	}

	_, err = s.Configure(context.Background(), &pluginv1.ConfigureRequest{Capability: pluginv1.Capability_CAPABILITY_TRANSCRIPTION})
	if status.Code(err) != codes.Unimplemented {
		t.Errorf("expected Unimplemented, got %v", err)
	}
}

func TestTranscriptionClientLifecycle(t *testing.T) {
	client := &fakeTranscriptionClient{}
	s := newServer(Config{
		Name: "fake",
		Transcription: func(ctx context.Context, opts Options) (llm.TranscriptionClient, error) {
			return client, nil
		},
	})

	desc, err := s.Describe(context.Background(), &pluginv1.DescribeRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if len(desc.GetCapabilities()) != 1 || desc.GetCapabilities()[0] != pluginv1.Capability_CAPABILITY_TRANSCRIPTION {
		t.Errorf("unexpected capabilities %v", desc.GetCapabilities())
	}

	conf, err := s.Configure(context.Background(), &pluginv1.ConfigureRequest{Capability: pluginv1.Capability_CAPABILITY_TRANSCRIPTION})
	if err != nil {
		t.Fatal(err)
	}
	transcription := s.transcriptionServer()
	res, err := transcription.Transcription(context.Background(), &pluginv1.TranscriptionRequest{ClientId: conf.GetClientId(), Audio: []byte("raw")})
	if err != nil {
		t.Fatal(err)
	}
	if res.GetText() != "raw" || res.GetUsage() != nil {
		t.Errorf("unexpected response %v", res)
	}

	if _, err := s.Release(context.Background(), &pluginv1.ReleaseRequest{ClientId: conf.GetClientId()}); err != nil {
		t.Fatal(err)
	}
	if client.closes != 1 {
		t.Errorf("expected one close, got %d", client.closes)
	}
	_, err = transcription.Transcription(context.Background(), &pluginv1.TranscriptionRequest{ClientId: conf.GetClientId(), Audio: []byte("raw")})
	if status.Code(err) != codes.NotFound {
		t.Errorf("expected NotFound after release, got %v", err)
	}
}
