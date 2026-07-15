"""Versioned synthesis output schema (FR-033).

The provider is instructed to emit JSON conforming to
``SYNTHESIS-JSON-SCHEMA.json`` (schema version ``1.0``). Because the provider
returns free text, we extract a JSON object tolerantly (fenced or bare) and
validate it with these Pydantic models, which mirror the JSON Schema
(``additionalProperties: false`` becomes ``extra="forbid"``; regex patterns are
enforced per field). Semantic reconstruction of missing fields is prohibited by
policy; validation either accepts the document as-is or rejects it.
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "1.0"

_CLAIM_ID = r"^C[1-9][0-9]*$"
_SOURCE_ID = r"^S[1-9][0-9]*$"
_SPAN_ID = r"^S[1-9][0-9]*-C[1-9][0-9]*$"


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=_SOURCE_ID)
    span_ids: list[str] = Field(min_length=1, max_length=10)
    support: str = Field(pattern=r"^(direct|indirect|conflicting)$")

    @property
    def unique_span_ids(self) -> list[str]:
        seen: list[str] = []
        for span_id in self.span_ids:
            if not re.match(_SPAN_ID, span_id):
                msg = f"span id {span_id!r} does not match {_SPAN_ID}"
                raise ValueError(msg)
            if span_id not in seen:
                seen.append(span_id)
        return seen


class SynthesisClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(pattern=_CLAIM_ID)
    text: str = Field(min_length=1, max_length=4000)
    citations: list[Citation] = Field(min_length=1, max_length=10)
    confidence: str = Field(pattern=r"^(high|medium|low)$")


class SourceNotUsed(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    reason: str = Field(max_length=1000)


class Coverage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Both keys are required by the JSON schema (may be empty arrays).
    sources_used: list[str]
    sources_not_used: list[SourceNotUsed]


class SynthesisDocument(BaseModel):
    """A validated synthesis answer conforming to schema version 1.0.

    All six top-level fields are required to match ``SYNTHESIS-JSON-SCHEMA.json``
    ``required``; a response missing any of them fails V1 validation.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1, max_length=20000)
    claims: list[SynthesisClaim] = Field(max_length=100)
    agreements: list[str] = Field(max_length=50)
    disagreements_or_uncertainties: list[str] = Field(max_length=50)
    coverage: Coverage
    limitations: list[str] = Field(max_length=50)


# Canonical JSON Schema string embedded verbatim from
# 08-rag-and-synthesis/SYNTHESIS-JSON-SCHEMA.json. It is placed in the prompt so
# the provider knows the exact required shape (PROMPT-SPEC.md).
SCHEMA_JSON = json.dumps(
    {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://sciquery.local/schemas/synthesis-output-1.0.json",
        "title": "SciQuery synthesis output",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "answer",
            "claims",
            "agreements",
            "disagreements_or_uncertainties",
            "coverage",
            "limitations",
        ],
        "properties": {
            "answer": {"type": "string", "minLength": 1, "maxLength": 20000},
            "claims": {
                "type": "array",
                "maxItems": 100,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["claim_id", "text", "citations", "confidence"],
                    "properties": {
                        "claim_id": {"type": "string", "pattern": _CLAIM_ID},
                        "text": {"type": "string", "minLength": 1, "maxLength": 4000},
                        "confidence": {"enum": ["high", "medium", "low"]},
                        "citations": {
                            "type": "array",
                            "minItems": 1,
                            "maxItems": 10,
                            "items": {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["source_id", "span_ids", "support"],
                                "properties": {
                                    "source_id": {"type": "string", "pattern": _SOURCE_ID},
                                    "span_ids": {
                                        "type": "array",
                                        "minItems": 1,
                                        "maxItems": 10,
                                        "uniqueItems": True,
                                        "items": {"type": "string", "pattern": _SPAN_ID},
                                    },
                                    "support": {
                                        "enum": ["direct", "indirect", "conflicting"]
                                    },
                                },
                            },
                        },
                    },
                },
            },
            "agreements": {
                "type": "array",
                "maxItems": 50,
                "items": {"type": "string", "maxLength": 2000},
            },
            "disagreements_or_uncertainties": {
                "type": "array",
                "maxItems": 50,
                "items": {"type": "string", "maxLength": 2000},
            },
            "coverage": {
                "type": "object",
                "additionalProperties": False,
                "required": ["sources_used", "sources_not_used"],
                "properties": {
                    "sources_used": {
                        "type": "array",
                        "uniqueItems": True,
                        "items": {"type": "string", "pattern": _SOURCE_ID},
                    },
                    "sources_not_used": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["source_id", "reason"],
                            "properties": {
                                "source_id": {"type": "string"},
                                "reason": {"type": "string", "maxLength": 1000},
                            },
                        },
                    },
                },
            },
            "limitations": {
                "type": "array",
                "maxItems": 50,
                "items": {"type": "string", "maxLength": 2000},
            },
        },
    },
    indent=2,
)


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


def extract_json_object(text: str) -> dict | None:
    """Tolerantly extract a single JSON object from ``text``.

    Handles fenced ```json blocks and bare objects with surrounding prose.
    Deterministic syntax cleanup only (V1): no semantic reconstruction. Returns
    ``None`` when no balanced JSON object is present (the legacy text path).
    """

    if not text:
        return None
    fenced = _FENCE_RE.search(text)
    candidates = []
    if fenced:
        candidates.append(fenced.group(1))
    bare = _first_balanced_object(text)
    if bare is not None:
        candidates.append(bare)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _first_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None
