"""SciQuery synthesis subpackage."""

from __future__ import annotations

from sciquery.synthesis.base import (
    BaseLLMProvider,
    BaseSynthesizer,
    Claim,
    SourceRef,
    SynthesisResult,
)
from sciquery.synthesis.context import ContextAssembler
from sciquery.synthesis.enforcement import CitationEnforcer, EnforcementReport
from sciquery.synthesis.llm import AnthropicProvider, MockLLMProvider, get_provider
from sciquery.synthesis.service import Synthesizer

__all__ = [
    "AnthropicProvider",
    "BaseLLMProvider",
    "BaseSynthesizer",
    "CitationEnforcer",
    "Claim",
    "ContextAssembler",
    "EnforcementReport",
    "MockLLMProvider",
    "SourceRef",
    "SynthesisResult",
    "Synthesizer",
    "get_provider",
]
