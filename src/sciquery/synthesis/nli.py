"""Local NLI entailment scoring for claim verification (CLAIM-VERIFICATION.md V4).

An :class:`NliScorer` returns the probability that a premise (a cited evidence
span) entails a hypothesis (a synthesized claim). It wraps a
``sentence_transformers.CrossEncoder`` NLI model, loaded lazily as a singleton
on the first :meth:`score` call -- the first synthesis request that reaches the
NLI path therefore pays the one-time model load; later calls reuse it. A plain
``scorer`` callable can be injected (tests) so no model is ever downloaded.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence

from sciquery.accelerator import resolve_device

# Injected per-pair scorer used by tests: (premise, hypothesis) -> P(entailment).
ScoreFn = Callable[[str, str], float]

DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"

# cross-encoder/nli-deberta-v3-* emit 3 logits ordered
# [contradiction, entailment, neutral]; entailment is index 1.
_ENTAILMENT_INDEX = 1


class NliScorer:
    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        scorer: ScoreFn | None = None,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self._scorer = scorer
        self.device = device
        self._model: object | None = None
        self._load_failed = False
        self._model_lock = threading.Lock()

    def score(self, premise: str, hypothesis: str) -> float:
        """Return P(premise entails hypothesis) in ``[0, 1]``."""

        return self.score_many([(premise, hypothesis)])[0]

    def score_many(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        if self._scorer is not None:
            return [float(self._scorer(premise, hypothesis)) for premise, hypothesis in pairs]
        model = self._load_model()
        logits = model.predict(list(pairs))  # type: ignore[attr-defined]
        return [_entailment_probability(values) for values in logits]

    def warmup(self) -> None:
        self._load_model()

    def _load_model(self) -> object:
        if self._model is not None:
            return self._model
        if self._load_failed:
            raise RuntimeError("NLI model is unavailable")
        with self._model_lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder

                    self._model = CrossEncoder(
                        self.model_name,
                        device=resolve_device(self.device),
                    )
                except Exception:
                    self._load_failed = True
                    raise
        return self._model


def _entailment_probability(logits: Sequence[float]) -> float:
    values = [float(value) for value in logits]
    if len(values) <= _ENTAILMENT_INDEX:
        return 0.0
    peak = max(values)
    exps = [math.exp(value - peak) for value in values]
    total = sum(exps)
    return exps[_ENTAILMENT_INDEX] / total if total else 0.0
