package anthropic

import (
	"regexp"
	"strconv"

	anthropicsdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/bornholm/genai/llm"
)

// thinkingStyle is the way a model takes its thinking configuration.
type thinkingStyle int

const (
	// thinkingBudget models take thinking.budget_tokens and think only
	// when asked to: Claude 4.5 and earlier, and any model name the
	// provider does not recognise, a gateway alias for instance.
	thinkingBudget thinkingStyle = iota
	// thinkingAdaptive models refuse budget_tokens, take thinking.type
	// adaptive and their depth from output_config.effort, and accept
	// thinking.type disabled: Claude Haiku, Sonnet and Opus from 4.6 on.
	// Whether they think when not asked to is modelTraits.thinksByDefault.
	thinkingAdaptive
	// thinkingAlwaysOn models are adaptive models that also refuse
	// thinking.type disabled: Claude Fable and Mythos, Sonnet and Opus
	// from 5.5 on. The lowest effort is the closest they get to no
	// thinking.
	thinkingAlwaysOn
)

// modelVersion extracts the family and, when there is one, the major and
// minor version from a Claude model id, wherever it sits in the string:
// claude-haiku-5-5, claude-sonnet-4.6, claude-sonnet-4-5-20250929,
// us.anthropic.claude-opus-4-1-v1:0, claude-mythos-preview. A date suffix
// is not mistaken for a minor version, which has at most two digits; the
// minor version follows a dash or, as some gateways write it, a dot.
var modelVersion = regexp.MustCompile(`claude-(haiku|sonnet|opus|fable|mythos)(?:-(\d+)(?:[-.](\d{1,2}))?)?(?:\D|$)`)

// modelTraits is what the request builder needs to know of a model.
type modelTraits struct {
	// style is the way the model takes its thinking configuration.
	style thinkingStyle
	// thinksByDefault models think when the request carries no thinking
	// field: Claude 5 and later, Fable and Mythos. Claude 4.6 to 4.8 only
	// think when asked to, adaptive as they are.
	thinksByDefault bool
	// refusesSampling models refuse a temperature, top_p or top_k other
	// than the default, thinking or not: Claude 4.7 and later, Fable and
	// Mythos.
	refusesSampling bool
	// takesXHigh models accept output_config.effort xhigh, which arrived
	// with Claude Opus 4.7; Claude 4.6 stops at high below max.
	takesXHigh bool
}

// modelTraitsOf tells how the given model takes its request. A name the
// provider does not recognise, a gateway alias for instance, is taken for a
// model that takes a thinking budget, as before adaptive thinking existed.
func modelTraitsOf(model string) modelTraits {
	match := modelVersion.FindStringSubmatch(model)
	if match == nil {
		return modelTraits{style: thinkingBudget}
	}
	family := match[1]

	// Fable and Mythos think whatever their version, a preview without
	// one included.
	if family == "fable" || family == "mythos" {
		return modelTraits{style: thinkingAlwaysOn, thinksByDefault: true, refusesSampling: true, takesXHigh: true}
	}
	if match[2] == "" {
		return modelTraits{style: thinkingBudget}
	}

	major, _ := strconv.Atoi(match[2])
	minor := 0
	if match[3] != "" {
		minor, _ = strconv.Atoi(match[3])
	}
	version := major*100 + minor

	traits := modelTraits{
		thinksByDefault: version >= 500,
		refusesSampling: version >= 407,
		takesXHigh:      version >= 407,
	}
	switch {
	case (family == "sonnet" || family == "opus") && version >= 505:
		traits.style = thinkingAlwaysOn
	case version >= 406:
		traits.style = thinkingAdaptive
	default:
		traits.style = thinkingBudget
	}
	return traits
}

// adaptiveEfforts maps an OpenAI-style reasoning effort to the
// output_config.effort of an adaptive model. Minimal has no counterpart and
// becomes the lowest level.
var adaptiveEfforts = map[llm.ReasoningEffort]anthropicsdk.OutputConfigEffort{
	llm.ReasoningEffortMinimal: anthropicsdk.OutputConfigEffortLow,
	llm.ReasoningEffortLow:     anthropicsdk.OutputConfigEffortLow,
	llm.ReasoningEffortMedium:  anthropicsdk.OutputConfigEffortMedium,
	llm.ReasoningEffortHigh:    anthropicsdk.OutputConfigEffortHigh,
	llm.ReasoningEffortXHigh:   anthropicsdk.OutputConfigEffortXhigh,
}

// configureAdaptiveThinking maps llm.ReasoningOptions to the thinking
// configuration of an adaptive model and reports whether thinking ended up
// on.
//
// No reasoning options send nothing: the model then thinks if it does by
// default, and the report says so, so that the temperature and a forced
// tool choice it would refuse are dropped. Reasoning turned off, by effort
// none or Enabled false, sends thinking.type disabled, or, on a model that
// refuses it, the lowest effort. An effort level sends adaptive thinking at
// the matching output_config.effort, xhigh becoming high on a model that
// lacks it; an unknown level or Enabled alone send adaptive thinking at the
// model's default effort. An explicit MaxTokens budget has no counterpart on
// these models: thinking stays adaptive at the effort given beside it, if
// any.
func configureAdaptiveThinking(params *anthropicsdk.MessageNewParams, reasoning *llm.ReasoningOptions, traits modelTraits) bool {
	if reasoning == nil {
		return traits.thinksByDefault
	}

	off := (reasoning.Enabled != nil && !*reasoning.Enabled) ||
		(reasoning.Effort != nil && *reasoning.Effort == llm.ReasoningEffortNone)
	if off {
		if traits.style == thinkingAlwaysOn {
			params.OutputConfig.Effort = anthropicsdk.OutputConfigEffortLow
			return true
		}
		params.Thinking = anthropicsdk.ThinkingConfigParamUnion{OfDisabled: &anthropicsdk.ThinkingConfigDisabledParam{}}
		return false
	}

	if reasoning.Effort == nil && reasoning.MaxTokens == nil && reasoning.Enabled == nil {
		return traits.thinksByDefault
	}

	params.Thinking = anthropicsdk.ThinkingConfigParamUnion{OfAdaptive: &anthropicsdk.ThinkingConfigAdaptiveParam{}}
	if reasoning.Effort != nil {
		if effort, known := adaptiveEfforts[*reasoning.Effort]; known {
			if effort == anthropicsdk.OutputConfigEffortXhigh && !traits.takesXHigh {
				effort = anthropicsdk.OutputConfigEffortHigh
			}
			params.OutputConfig.Effort = effort
		}
	}
	return true
}
