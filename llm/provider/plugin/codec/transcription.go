package codec

import (
	"github.com/bornholm/genai/llm"
	pluginv1 "github.com/bornholm/genai/llm/provider/plugin/proto/genai/plugin/v1"
)

// TranscriptionRequestToProto converts the audio and its options. The format
// travels as given: an empty one is left to the plugin to detect. The
// temperature is copied, so that the message holds no reference into the
// caller's options; nil stays unset and 0 stays explicit. Nil options are
// the zero options: every field is left to the provider's default.
func TranscriptionRequestToProto(clientID string, audio []byte, opts *llm.TranscriptionOptions) *pluginv1.TranscriptionRequest {
	if opts == nil {
		opts = &llm.TranscriptionOptions{}
	}
	encoded := &pluginv1.TranscriptionRequest{
		ClientId: clientID,
		Audio:    audio,
		Format:   string(opts.Format),
		Language: opts.Language,
		Prompt:   opts.Prompt,
	}
	if opts.Temperature != nil {
		temperature := *opts.Temperature
		encoded.Temperature = &temperature
	}
	return encoded
}

// TranscriptionOptionsFromProto rebuilds the option funcs of a request. Only
// the options that are set become funcs: an unset temperature stays unset
// rather than turning into 0.
func TranscriptionOptionsFromProto(req *pluginv1.TranscriptionRequest) []llm.TranscriptionOptionFunc {
	var funcs []llm.TranscriptionOptionFunc
	if format := req.GetFormat(); format != "" {
		funcs = append(funcs, llm.WithAudioFormat(llm.AudioFormat(format)))
	}
	if language := req.GetLanguage(); language != "" {
		funcs = append(funcs, llm.WithTranscriptionLanguage(language))
	}
	if prompt := req.GetPrompt(); prompt != "" {
		funcs = append(funcs, llm.WithTranscriptionPrompt(prompt))
	}
	if req.Temperature != nil {
		funcs = append(funcs, llm.WithTranscriptionTemperature(req.GetTemperature()))
	}
	return funcs
}

// TranscriptionResponseToProto converts a response, with the audio duration
// and the cost when the usage reports them.
func TranscriptionResponseToProto(res llm.TranscriptionResponse) *pluginv1.TranscriptionResponse {
	result := &pluginv1.TranscriptionResponse{Text: res.Text(), Language: res.Language()}
	if usage := res.Usage(); usage != nil {
		encoded := &pluginv1.TranscriptionUsage{
			InputTokens:  usage.InputTokens(),
			OutputTokens: usage.OutputTokens(),
			TotalTokens:  usage.TotalTokens(),
			AudioSeconds: usage.AudioSeconds(),
		}
		if cr, ok := usage.(llm.CostReportingUsage); ok {
			if amount, currency, ok := cr.Cost(); ok {
				encoded.Cost = &amount
				encoded.CostCurrency = currency
			}
		}
		result.Usage = encoded
	}
	return result
}

// TranscriptionResponseFromProto rebuilds a response. A missing usage stays
// nil, as llm.TranscriptionResponse allows.
func TranscriptionResponseFromProto(res *pluginv1.TranscriptionResponse) llm.TranscriptionResponse {
	var usage llm.TranscriptionUsage
	if u := res.GetUsage(); u != nil {
		if u.Cost != nil {
			usage = llm.NewTranscriptionUsageWithCost(u.GetInputTokens(), u.GetOutputTokens(), u.GetTotalTokens(), u.GetAudioSeconds(), u.GetCost(), u.GetCostCurrency())
		} else {
			usage = llm.NewTranscriptionUsage(u.GetInputTokens(), u.GetOutputTokens(), u.GetTotalTokens(), u.GetAudioSeconds())
		}
	}
	return llm.NewTranscriptionResponse(res.GetText(), res.GetLanguage(), usage)
}
