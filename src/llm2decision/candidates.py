"""Use the existing multilingual binary decision head to verify candidate answers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import Any, TypedDict

# Fixed before evaluating the examples. Each candidate is presented independently.
_TEMPLATES = {
    "en": "{question} Is “{candidate}” a correct answer?",
    "zh": "{question} “{candidate}”是正确答案吗？",
    "ja": "{question} 「{candidate}」は正しい答えですか？",
    "ko": "{question} “{candidate}”라는 답이 맞나요?",
    "es": "{question} ¿Es «{candidate}» una respuesta correcta?",
    "fr": "{question} « {candidate} » est-il une réponse correcte ?",
    "de": "{question} Ist „{candidate}“ eine richtige Antwort?",
    "ru": "{question} Верен ли ответ «{candidate}»?",
}


class RankedCandidate(TypedDict):
    index: int
    candidate: str
    score: float


def _check_text(value: str, field: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string.")
    if not value.strip():
        raise ValueError(f"{field} cannot be empty.")


def _prompt(question: str, candidate: str, lang: str) -> str:
    _check_text(question, "question")
    _check_text(candidate, "candidate")
    if lang not in _TEMPLATES:
        raise ValueError("Choose one of the eight supported languages.")
    if "{candidate}" in question:
        # Never evaluate format fields in user-controlled text.
        return question.replace("{candidate}", candidate)
    return _TEMPLATES[lang].format(question=question, candidate=candidate)


class CandidateMethods(ABC):
    """Common decision API for local and Hub-loaded model exports."""

    @abstractmethod
    def predict(self, question: str, lang: str = "en") -> dict[str, Any]:
        """Compute a binary prediction including a signed margin."""

    def binary(self, question: str, lang: str = "en") -> dict[str, Any]:
        """Return the same yes/no prediction and signed margin as predict()."""
        _check_text(question, "question")
        return self.predict(question, lang=lang)

    def score(self, question: str, candidate: str, lang: str = "en") -> float:
        """Verify one candidate, returning its uncalibrated signed margin.

        Use a literal {candidate} within the question for direct substitution.
        Otherwise use a fixed verification question in the requested language.
        """
        return float(self.binary(_prompt(question, candidate, lang), lang)["margin"])

    def rank(
        self, question: str, candidates: Iterable[str], lang: str = "en"
    ) -> list[RankedCandidate]:
        """Rank candidates by descending margin, retaining original indices.

        Equal scores preserve input order. Duplicate strings have separate
        indices but share one score within this call.
        """
        if isinstance(candidates, (str, bytes, Mapping, AbstractSet)):
            raise TypeError("Provide an ordered collection of candidate strings.")
        choices = list(candidates)
        if not choices:
            raise ValueError("At least one candidate is required.")
        for candidate in choices:
            _check_text(candidate, "candidate")
        scores = {
            candidate: self.score(question, candidate, lang)
            for candidate in dict.fromkeys(choices)
        }
        result = [
            RankedCandidate(index=i, candidate=candidate, score=scores[candidate])
            for i, candidate in enumerate(choices)
        ]
        return sorted(result, key=lambda row: row["score"], reverse=True)

    def choose(
        self, question: str, candidates: Iterable[str], lang: str = "en"
    ) -> RankedCandidate:
        """Return the highest-scoring row, choosing the first input on a tie."""
        return self.rank(question, candidates, lang)[0]
