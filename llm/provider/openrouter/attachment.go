package openrouter

import (
	"encoding/base64"
	"fmt"
	"strings"

	"github.com/bornholm/genai/llm"
	"github.com/pkg/errors"
	"github.com/revrost/go-openrouter"
)

// OpenRouterAttachmentValidator implements provider-specific validation for OpenRouter
type OpenRouterAttachmentValidator struct {
	model string
}

// ValidateAttachment implements llm.AttachmentValidator - Layer 2 validation
func (v *OpenRouterAttachmentValidator) ValidateAttachment(attachment llm.Attachment) error {

	// Validate attachment type support
	switch attachment.Type() {
	case llm.AttachmentTypeImage:
		return v.validateImageAttachment(attachment)
	case llm.AttachmentTypeAudio:
		return v.validateAudioAttachment(attachment)
	case llm.AttachmentTypeVideo:
		return llm.NewAttachmentError("provider", "type", "video attachments support depends on the underlying model via OpenRouter")
	case llm.AttachmentTypeDocument:
		return v.validateDocumentAttachment(attachment)
	default:
		return llm.NewAttachmentError("provider", "type", fmt.Sprintf("unsupported attachment type: %s", attachment.Type()))
	}
}

// validateImageAttachment validates image-specific constraints for OpenRouter
func (v *OpenRouterAttachmentValidator) validateImageAttachment(attachment llm.Attachment) error {
	// OpenRouter generally supports common image formats
	supportedMimeTypes := []string{
		"image/png",
		"image/jpeg",
		"image/jpg", // not registered, sent as image/jpeg
		"image/webp",
		"image/gif",
	}

	mimeType := strings.ToLower(attachment.MimeType())
	supported := false
	for _, supportedType := range supportedMimeTypes {
		if mimeType == supportedType {
			supported = true
			break
		}
	}

	if !supported {
		return llm.NewAttachmentError("provider", "mime_type", fmt.Sprintf("potentially unsupported image MIME type: %s (commonly supported: %v)", attachment.MimeType(), supportedMimeTypes))
	}

	// For base64 attachments, apply reasonable size limits
	if attachment.Source() == llm.AttachmentSourceBase64 {
		data := attachment.Data()
		// Remove data URL prefix if present
		if strings.HasPrefix(data, "data:") {
			parts := strings.SplitN(data, ",", 2)
			if len(parts) == 2 {
				data = parts[1]
			}
		}

		// Apply a conservative size limit (varies by underlying model)
		maxBase64Size := 10 * 1024 * 1024 * 4 / 3 // ~13.3MB in base64
		if len(data) > maxBase64Size {
			return llm.NewAttachmentError("provider", "size", fmt.Sprintf("image size may exceed limits for some models (estimated size: %d bytes)", len(data)*3/4))
		}
	}

	return nil
}

// validateAudioAttachment checks that an audio attachment can be sent as an
// input_audio part. Whether the model reads audio is not known here: OpenRouter
// answers with an error when it does not.
func (v *OpenRouterAttachmentValidator) validateAudioAttachment(attachment llm.Attachment) error {
	if attachment.Source() != llm.AttachmentSourceBase64 {
		return llm.NewAttachmentError("provider", "source", "URL-based audio is not supported; please download and embed the content as base64")
	}
	if _, err := audioFormat(attachment.MimeType()); err != nil {
		return llm.NewAttachmentErrorWithCause("provider", "mime_type", err.Error(), err)
	}

	data := attachment.Data()
	if strings.HasPrefix(data, "data:") {
		if _, payload, ok := strings.Cut(data, ","); ok {
			data = payload
		}
	}
	if len(data) > maxAudioBase64Size {
		return llm.NewAttachmentError("provider", "size", fmt.Sprintf("audio size may exceed limits for some models (estimated size: %d bytes, limit: %d bytes)", len(data)*3/4, maxAudioBase64Size*3/4))
	}

	return nil
}

// maxAudioBase64Size bounds the base64 payload of an input_audio part
// (about 20MB of audio), so an oversized recording fails here rather than
// upstream.
const maxAudioBase64Size = 20 * 1024 * 1024 * 4 / 3

// audioFormats maps the audio MIME subtypes to the format of an input_audio
// part, including the registered and legacy spellings of mp3, wav and m4a.
var audioFormats = map[string]string{
	"mp3":      "mp3",
	"mpeg":     "mp3",
	"mpeg3":    "mp3",
	"x-mpeg":   "mp3",
	"wav":      "wav",
	"x-wav":    "wav",
	"wave":     "wav",
	"vnd.wave": "wav",
	"aiff":     "aiff",
	"x-aiff":   "aiff",
	"aac":      "aac",
	"ogg":      "ogg",
	"flac":     "flac",
	"x-flac":   "flac",
	"m4a":      "m4a",
	"x-m4a":    "m4a",
	"mp4":      "m4a",
	"pcm16":    "pcm16",
	"pcm24":    "pcm24",
	"webm":     "webm",
	"opus":     "opus",
}

// audioFormat returns the input_audio format of an audio MIME type.
//
// It ignores case and drops a MIME parameter (";codecs=..."). The llm
// constructors reject parameters and dotted subtypes such as vnd.wave, so
// those cases only matter for an llm.Attachment implemented elsewhere.
func audioFormat(mimeType string) (string, error) {
	subtype := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(mimeType)), "audio/")
	if i := strings.IndexByte(subtype, ';'); i >= 0 {
		subtype = strings.TrimSpace(subtype[:i])
	}
	format, ok := audioFormats[subtype]
	if !ok {
		return "", errors.Errorf("unsupported audio format: %s (supported: mp3, wav, aiff, aac, ogg, flac, m4a, pcm16, pcm24, webm, opus)", mimeType)
	}
	return format, nil
}

// validateDocumentAttachment validates document-specific constraints for OpenRouter
func (v *OpenRouterAttachmentValidator) validateDocumentAttachment(attachment llm.Attachment) error {
	mimeType := strings.ToLower(attachment.MimeType())

	// Check if it's a text/* MIME type
	if !strings.HasPrefix(mimeType, "text/") {
		return llm.NewAttachmentError("provider", "mime_type", fmt.Sprintf("unsupported document MIME type: %s (only text/* types are supported)", attachment.MimeType()))
	}

	// For base64 attachments, check size limits
	if attachment.Source() == llm.AttachmentSourceBase64 {
		data := attachment.Data()
		// Remove data URL prefix if present
		if strings.HasPrefix(data, "data:") {
			parts := strings.SplitN(data, ",", 2)
			if len(parts) == 2 {
				data = parts[1]
			}
		}

		// Decode base64 to check actual content size
		decoded, err := base64.StdEncoding.DecodeString(data)
		if err != nil {
			return llm.NewAttachmentError("provider", "data", fmt.Sprintf("invalid base64 encoding for document: %v", err))
		}

		// Apply a reasonable size limit for text content (varies by underlying model)
		// Approximately 1MB of text should be safe for most models
		maxTextSize := 1 * 1024 * 1024 // 1MB
		if len(decoded) > maxTextSize {
			return llm.NewAttachmentError("provider", "size", fmt.Sprintf("document size may exceed limits for some models (size: %d bytes)", len(decoded)))
		}
	}

	return nil
}

// NewOpenRouterAttachmentValidator creates a new OpenRouter attachment validator
func NewOpenRouterAttachmentValidator(model string) *OpenRouterAttachmentValidator {
	return &OpenRouterAttachmentValidator{
		model: model,
	}
}

var _ llm.AttachmentValidator = &OpenRouterAttachmentValidator{}

// ConvertAttachmentToContent converts an attachment to OpenRouter content
// format. The result always holds its parts in Multi, textContent first when
// it is not empty, then the attachment's own part.
func ConvertAttachmentToContent(attachment llm.Attachment, textContent string) (openrouter.Content, error) {
	switch attachment.Type() {
	case llm.AttachmentTypeImage:
		return convertImageAttachment(attachment, textContent)
	case llm.AttachmentTypeDocument:
		return convertDocumentAttachment(attachment, textContent)
	case llm.AttachmentTypeAudio:
		return convertAudioAttachment(attachment, textContent)
	default:
		return openrouter.Content{}, errors.Errorf("unsupported attachment type for conversion: %s", attachment.Type())
	}
}

// convertImageAttachment converts an image attachment to OpenRouter content format
func convertImageAttachment(attachment llm.Attachment, textContent string) (openrouter.Content, error) {
	parts := make([]openrouter.ChatMessagePart, 0)

	// Add text content if present
	if textContent != "" {
		parts = append(parts, openrouter.ChatMessagePart{
			Type: openrouter.ChatMessagePartTypeText,
			Text: textContent,
		})
	}

	// Add image part
	switch attachment.Source() {
	case llm.AttachmentSourceBase64:
		// For base64, format as data URL, rebuilt from the attachment MIME
		// type when the data already is one
		data := attachment.Data()
		if strings.HasPrefix(data, "data:") {
			if _, payload, ok := strings.Cut(data, ","); ok {
				data = payload
			}
		}
		mimeType := strings.ToLower(attachment.MimeType())
		if mimeType == "image/jpg" {
			mimeType = "image/jpeg"
		}
		data = fmt.Sprintf("data:%s;base64,%s", mimeType, data)

		parts = append(parts, openrouter.ChatMessagePart{
			Type: openrouter.ChatMessagePartTypeImageURL,
			ImageURL: &openrouter.ChatMessageImageURL{
				URL: data,
			},
		})

	case llm.AttachmentSourceURL:
		parts = append(parts, openrouter.ChatMessagePart{
			Type: openrouter.ChatMessagePartTypeImageURL,
			ImageURL: &openrouter.ChatMessageImageURL{
				URL: attachment.Data(),
			},
		})

	default:
		return openrouter.Content{}, errors.Errorf("unsupported attachment source: %s", attachment.Source())
	}

	return openrouter.Content{
		Multi: parts,
	}, nil
}

// convertDocumentAttachment converts a document attachment to OpenRouter content format
// For text/* MIME types, the content is decoded from base64 and included as text
func convertDocumentAttachment(attachment llm.Attachment, textContent string) (openrouter.Content, error) {
	// Only support text/* MIME types
	mimeType := strings.ToLower(attachment.MimeType())
	if !strings.HasPrefix(mimeType, "text/") {
		return openrouter.Content{}, errors.Errorf("unsupported document MIME type for conversion: %s (only text/* types are supported)", attachment.MimeType())
	}

	var documentContent string

	switch attachment.Source() {
	case llm.AttachmentSourceBase64:
		data := attachment.Data()
		// Remove data URL prefix if present
		if strings.HasPrefix(data, "data:") {
			parts := strings.SplitN(data, ",", 2)
			if len(parts) == 2 {
				data = parts[1]
			}
		}

		// Decode base64 to get the actual text content
		decoded, err := base64.StdEncoding.DecodeString(data)
		if err != nil {
			return openrouter.Content{}, errors.Errorf("failed to decode base64 document content: %v", err)
		}

		documentContent = string(decoded)

	case llm.AttachmentSourceURL:
		// For URL-based text documents, we can't include the content directly
		// Return an error suggesting to download and embed the content
		return openrouter.Content{}, errors.Errorf("URL-based text documents are not supported; please download and embed the content as base64")

	default:
		return openrouter.Content{}, errors.Errorf("unsupported attachment source: %s", attachment.Source())
	}

	parts := make([]openrouter.ChatMessagePart, 0)

	// Add text content if present
	if textContent != "" {
		parts = append(parts, openrouter.ChatMessagePart{
			Type: openrouter.ChatMessagePartTypeText,
			Text: textContent,
		})
	}

	// Add document content as text
	parts = append(parts, openrouter.ChatMessagePart{
		Type: openrouter.ChatMessagePartTypeText,
		Text: documentContent,
	})

	return openrouter.Content{
		Multi: parts,
	}, nil
}

// convertAudioAttachment converts an audio attachment to OpenRouter content format
func convertAudioAttachment(attachment llm.Attachment, textContent string) (openrouter.Content, error) {
	parts := make([]openrouter.ChatMessagePart, 0)

	// Add text content if present
	if textContent != "" {
		parts = append(parts, openrouter.ChatMessagePart{
			Type: openrouter.ChatMessagePartTypeText,
			Text: textContent,
		})
	}

	format, err := audioFormat(attachment.MimeType())
	if err != nil {
		return openrouter.Content{}, errors.WithStack(err)
	}

	// Get audio data
	var audioData string
	switch attachment.Source() {
	case llm.AttachmentSourceBase64:
		data := attachment.Data()
		// Remove data URL prefix if present
		if strings.HasPrefix(data, "data:") {
			parts := strings.SplitN(data, ",", 2)
			if len(parts) == 2 {
				data = parts[1]
			}
		}
		audioData = data
	case llm.AttachmentSourceURL:
		return openrouter.Content{}, errors.Errorf("URL-based audio is not supported; please download and embed the content as base64")
	default:
		return openrouter.Content{}, errors.Errorf("unsupported attachment source: %s", attachment.Source())
	}

	// Add audio part
	parts = append(parts, openrouter.ChatMessagePart{
		Type: openrouter.ChatMessagePartTypeInputAudio,
		InputAudio: &openrouter.ChatMessageInputAudio{
			Data:   audioData,
			Format: openrouter.AudioFormat(format),
		},
	})

	return openrouter.Content{
		Multi: parts,
	}, nil
}
