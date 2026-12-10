package codec

import (
	"github.com/bornholm/genai/llm"
	pluginv1 "github.com/bornholm/genai/llm/provider/plugin/proto/genai/plugin/v1"
	"github.com/pkg/errors"
)

// ImageGenerationRequestToProto converts a prompt and its options. Nil
// options are the zero options: every field is left to the provider's
// default.
func ImageGenerationRequestToProto(clientID, prompt string, opts *llm.ImageGenerationOptions) *pluginv1.ImageGenerationRequest {
	if opts == nil {
		opts = &llm.ImageGenerationOptions{}
	}
	return &pluginv1.ImageGenerationRequest{
		ClientId:    clientID,
		Prompt:      prompt,
		Count:       int64(opts.Count),
		Size:        opts.Size,
		AspectRatio: opts.AspectRatio,
		Quality:     opts.Quality,
	}
}

// ImageGenerationOptionsFromProto rebuilds the option funcs of a request.
// Only the options that are set become funcs, so that the provider sees the
// same defaults it would see in process.
func ImageGenerationOptionsFromProto(req *pluginv1.ImageGenerationRequest) []llm.ImageGenerationOptionFunc {
	var funcs []llm.ImageGenerationOptionFunc
	if count := req.GetCount(); count != 0 {
		funcs = append(funcs, llm.WithImageCount(int(count)))
	}
	if size := req.GetSize(); size != "" {
		funcs = append(funcs, llm.WithImageSize(size))
	}
	if ratio := req.GetAspectRatio(); ratio != "" {
		funcs = append(funcs, llm.WithImageAspectRatio(ratio))
	}
	if quality := req.GetQuality(); quality != "" {
		funcs = append(funcs, llm.WithImageQuality(quality))
	}
	return funcs
}

// ImageGenerationResponseToProto converts a response. The images travel as
// raw bytes, and the cost when the usage reports one. A nil image is an
// error rather than a skipped entry: the host would otherwise get fewer
// images than it asked for, with nothing to explain the shortfall.
func ImageGenerationResponseToProto(res llm.ImageGenerationResponse) (*pluginv1.ImageGenerationResponse, error) {
	images := make([]*pluginv1.GeneratedImage, 0, len(res.Images()))
	for i, image := range res.Images() {
		if image == nil {
			return nil, errors.Errorf("image %d of %d is nil", i, len(res.Images()))
		}
		images = append(images, &pluginv1.GeneratedImage{
			Data:          image.Data(),
			MediaType:     image.MediaType(),
			RevisedPrompt: image.RevisedPrompt(),
		})
	}
	result := &pluginv1.ImageGenerationResponse{Images: images}
	if usage := res.Usage(); usage != nil {
		encoded := &pluginv1.ImageGenerationUsage{
			InputTokens:  usage.InputTokens(),
			OutputTokens: usage.OutputTokens(),
			TotalTokens:  usage.TotalTokens(),
		}
		if cr, ok := usage.(llm.CostReportingUsage); ok {
			if amount, currency, ok := cr.Cost(); ok {
				encoded.Cost = &amount
				encoded.CostCurrency = currency
			}
		}
		result.Usage = encoded
	}
	return result, nil
}

// ImageGenerationResponseFromProto rebuilds a response. A missing usage stays
// nil, as llm.ImageGenerationResponse allows.
func ImageGenerationResponseFromProto(res *pluginv1.ImageGenerationResponse) llm.ImageGenerationResponse {
	images := make([]llm.GeneratedImage, 0, len(res.GetImages()))
	for _, image := range res.GetImages() {
		images = append(images, llm.NewGeneratedImage(image.GetData(), image.GetMediaType(), image.GetRevisedPrompt()))
	}
	var usage llm.ImageGenerationUsage
	if u := res.GetUsage(); u != nil {
		if u.Cost != nil {
			usage = llm.NewImageGenerationUsageWithCost(u.GetInputTokens(), u.GetOutputTokens(), u.GetTotalTokens(), u.GetCost(), u.GetCostCurrency())
		} else {
			usage = llm.NewImageGenerationUsage(u.GetInputTokens(), u.GetOutputTokens(), u.GetTotalTokens())
		}
	}
	return llm.NewImageGenerationResponse(images, usage)
}
