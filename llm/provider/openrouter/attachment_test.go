package openrouter

import (
	"testing"

	openrouter "github.com/revrost/go-openrouter"
)

func TestAudioFormat(t *testing.T) {
	for mimeType, want := range map[string]string{
		"audio/mp3":                 "mp3",
		"audio/mpeg":                "mp3",
		"audio/mpeg3":               "mp3",
		"audio/x-mpeg":              "mp3",
		"audio/wav":                 "wav",
		"audio/x-wav":               "wav",
		"audio/wave":                "wav",
		"audio/vnd.wave":            "wav",
		"audio/aiff":                "aiff",
		"audio/x-aiff":              "aiff",
		"audio/aac":                 "aac",
		"audio/ogg":                 "ogg",
		"audio/flac":                "flac",
		"audio/x-flac":              "flac",
		"audio/m4a":                 "m4a",
		"audio/x-m4a":               "m4a",
		"audio/mp4":                 "m4a",
		"audio/pcm16":               "pcm16",
		"audio/pcm24":               "pcm24",
		"audio/webm":                "webm",
		"audio/opus":                "opus",
		" Audio/WAV ":               "wav",
		"audio/ogg; codecs=opus":    "ogg",
		"audio/mpeg;codecs=\"mp3\"": "mp3",
	} {
		got, err := audioFormat(mimeType)
		if err != nil || got != want {
			t.Errorf("audioFormat(%q) = %q, %v, want %q", mimeType, got, err, want)
		}
	}

	for _, mimeType := range []string{"audio/midi", "audio/", "video/mp4", "application/ogg"} {
		if got, err := audioFormat(mimeType); err == nil {
			t.Errorf("audioFormat(%q) = %q, want an error", mimeType, got)
		}
	}
}

// TestAudioFormats_DeclaredBySDK checks that every format the table sends is
// one go-openrouter declares for input_audio.
func TestAudioFormats_DeclaredBySDK(t *testing.T) {
	declared := map[openrouter.AudioFormat]bool{
		openrouter.AudioFormatMp3: true, openrouter.AudioFormatWav: true,
		openrouter.AudioFormatFlac: true, openrouter.AudioFormatOpus: true,
		openrouter.AudioFormatPcm16: true, openrouter.AudioFormatPcm24: true,
		openrouter.AudioFormatAiff: true, openrouter.AudioFormatAac: true,
		openrouter.AudioFormatOgg: true, openrouter.AudioFormatM4a: true,
		openrouter.AudioFormatWebm: true,
	}
	for subtype, format := range audioFormats {
		if !declared[openrouter.AudioFormat(format)] {
			t.Errorf("audioFormats[%q] = %q, not an input_audio format of go-openrouter", subtype, format)
		}
	}
}
