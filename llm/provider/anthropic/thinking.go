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
	// thinkingAdaptive models think by default, refuse budget_tokens,
	// take their depth from output_config.effort and accept
	// thinking.type disabled: Claude Haiku, Sonnet and Opus from 4.6 on.
	thinkingAdaptive
	// thinkingAlwaysOn models are adaptive models that also refuse
	// thinking.type disabled: Claude Fable and Mythos, Sonnet and Opus
	// from 5.5 on. The lowest effort is the closest they get to no
	// thinking.
	thinkingAlwaysOn
)

// modelVersion extracts the family, major and minor version from a Claude
// model id, wherever it sits in the string: claude-haiku-5-5,
// claude-sonnet-4-5-20250929, us.anthropic.claude-opus-4-1-v1:0. A date
// suffix is not mistaken for a minor version, which has at most two digits.
var modelVersion = regexp.MustCompile(`claude-(haiku|sonnet|opus|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?:\D|$)`)

// thinkingStyleOf tells how the given model takes its thinking
// configuration.
func thinkingStyleOf(model string) thinkingStyle {
	match := modelVersion.FindStringSubmatch(model)
	if match == nil {
		return thinkingBudget
	}
	family := match[1]
	major, _ := strconv.Atoi(match[2])
	minor := 0
	if match[3] != "" {
		minor, _ = strconv.Atoi(match[3])
	}
	version := major*100 + minor

	switch {
	case family == "fable" || family == "mythos":
		return thinkingAlwaysOn
	case (family == "sonnet" || family == "opus") && version >= 505:
		return thinkingAlwaysOn
	case version >= 406:
		return thinkingAdaptive
	default:
		return thinkingBudget
	}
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
// No reasoning options send nothing and report thinking off, as on any
// other model: the request is the caller's, temperature and tool_choice
// included, even though these models think by default. Reasoning turned off,
// by effort none or Enabled false, sends thinking.type disabled, or, on a
// model that refuses it, the lowest effort. An effort level sends adaptive
// thinking at the matching output_config.effort; an unknown level or
// Enabled alone send adaptive thinking at the model's default effort. An
// explicit MaxTokens budget has no counterpart on these models: thinking
// stays adaptive at the effort given beside it, if any.
func configureAdaptiveThinking(params *anthropicsdk.MessageNewParams, reasoning *llm.ReasoningOptions, style thinkingStyle) bool {
	if reasoning == nil {
		return false
	}

	off := (reasoning.Enabled != nil && !*reasoning.Enabled) ||
		(reasoning.Effort != nil && *reasoning.Effort == llm.ReasoningEffortNone)
	if off {
		if style == thinkingAlwaysOn {
			params.OutputConfig.Effort = anthropicsdk.OutputConfigEffortLow
			return true
		}
		params.Thinking = anthropicsdk.ThinkingConfigParamUnion{OfDisabled: &anthropicsdk.ThinkingConfigDisabledParam{}}
		return false
	}

	if reasoning.Effort == nil && reasoning.MaxTokens == nil && reasoning.Enabled == nil {
		return false
	}

	params.Thinking = anthropicsdk.ThinkingConfigParamUnion{OfAdaptive: &anthropicsdk.ThinkingConfigAdaptiveParam{}}
	if reasoning.Effort != nil {
		if effort, known := adaptiveEfforts[*reasoning.Effort]; known {
			params.OutputConfig.Effort = effort
		}
	}
	return true
}
