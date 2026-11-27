"""Provider response extractors for `confidence_signal` (`SignalFrom`) and scores."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from .models import ConfidenceSignal

__all__ = ["ConfidenceFrom", "SignalFrom", "confidence_from", "signal_from"]


def _is_valid_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _extract_openai_logprobs(response: Any) -> list[float] | None:
    """Extract `choices[0].logprobs.content[*].logprob` from an OpenAI SDK model or dict."""
    if response is None:
        return None
    choices = (
        response.get("choices")
        if isinstance(response, Mapping)
        else getattr(response, "choices", None)
    )
    if not choices or not isinstance(choices, Sequence):
        return None
    first = choices[0]
    if first is None:
        return None
    logprobs_obj = (
        first.get("logprobs") if isinstance(first, Mapping) else getattr(first, "logprobs", None)
    )
    if logprobs_obj is None:
        return None
    content = (
        logprobs_obj.get("content")
        if isinstance(logprobs_obj, Mapping)
        else getattr(logprobs_obj, "content", None)
    )
    if not content or not isinstance(content, Sequence):
        return None

    extracted: list[float] = []
    for item in content:
        lp = item.get("logprob") if isinstance(item, Mapping) else getattr(item, "logprob", None)
        if not _is_valid_number(lp):
            return None
        extracted.append(float(lp))
    return extracted or None


def _extract_bedrock_logprobs(response: Any) -> list[float] | None:
    """Extract `logprobs` or Cohere `generations[0].token_likelihoods[*].likelihood`."""
    if response is None:
        return None
    raw_logprobs = (
        response.get("logprobs")
        if isinstance(response, Mapping)
        else getattr(response, "logprobs", None)
    )
    if (
        raw_logprobs
        and isinstance(raw_logprobs, Sequence)
        and not isinstance(raw_logprobs, (str, bytes))
    ):
        vals: list[float] = []
        for lp in raw_logprobs:
            if not _is_valid_number(lp):
                return None
            vals.append(float(lp))
        if vals:
            return vals

    generations = (
        response.get("generations")
        if isinstance(response, Mapping)
        else getattr(response, "generations", None)
    )
    if not generations or not isinstance(generations, Sequence):
        return None
    first = generations[0]
    if first is None:
        return None
    likelihoods = (
        first.get("token_likelihoods")
        if isinstance(first, Mapping)
        else getattr(first, "token_likelihoods", None)
    )
    if not likelihoods or not isinstance(likelihoods, Sequence):
        return None

    extracted: list[float] = []
    for tok in likelihoods:
        val = (
            tok.get("likelihood")
            if isinstance(tok, Mapping)
            else getattr(tok, "likelihood", None)
        )
        if not _is_valid_number(val):
            return None
        extracted.append(float(val))
    return extracted or None


def _extract_bedrock_probabilities(response: Any) -> list[float] | None:
    """Extract `token_probabilities` / `tokenProbabilities` in [0.0, 1.0] when exposed."""
    if response is None:
        return None
    raw_probs: Any = None
    if isinstance(response, Mapping):
        raw_probs = response.get("token_probabilities")
        if raw_probs is None:
            raw_probs = response.get("tokenProbabilities")
    else:
        raw_probs = getattr(response, "token_probabilities", None)
        if raw_probs is None:
            raw_probs = getattr(response, "tokenProbabilities", None)
    if not raw_probs or not isinstance(raw_probs, Sequence) or isinstance(raw_probs, (str, bytes)):
        return None

    vals: list[float] = []
    for p in raw_probs:
        if not _is_valid_number(p) or not (0.0 <= float(p) <= 1.0):
            return None
        vals.append(float(p))
    return vals or None


class SignalFrom:
    """Build a verified `ConfidenceSignal` from raw LLM provider output (`Lelu-ai/lelu#121`).

    Mirrors `LeluClient.signalFrom` in the TypeScript SDK (`openai`, `anthropic`,
    `bedrock`, `local`). Returns `None` whenever a model response carries no
    real token/entropy data so the engine's `MissingSignalMode` decides instead
    of fabricating a default score.
    """

    @staticmethod
    def openai(response: Any) -> ConfidenceSignal | None:
        """Build `ConfidenceSignal(provider="openai", ...)` from chat completions."""
        logprobs = _extract_openai_logprobs(response)
        if not logprobs:
            return None
        return ConfidenceSignal(provider="openai", token_logprobs=logprobs)

    @staticmethod
    def anthropic(_response: Any) -> None:
        """Anthropic exposes no token-level logprobs — always returns `None`."""
        return None

    @staticmethod
    def bedrock(response: Any) -> ConfidenceSignal | None:
        """Build `ConfidenceSignal(provider="bedrock", ...)` from Bedrock responses.

        Supports Cohere `generations[0].token_likelihoods`, raw `logprobs`, and
        `token_probabilities`. Returns `None` for models that expose no token
        signal (such as Anthropic Claude on Bedrock).
        """
        logprobs = _extract_bedrock_logprobs(response)
        if logprobs:
            return ConfidenceSignal(provider="bedrock", token_logprobs=logprobs)
        probs = _extract_bedrock_probabilities(response)
        if probs:
            return ConfidenceSignal(provider="bedrock", token_probabilities=probs)
        return None

    @staticmethod
    def local(
        data: Mapping[str, Any] | None = None,
        *,
        token_probabilities: Sequence[float] | None = None,
        entropy: float | None = None,
        entropy_max: float | None = None,
    ) -> ConfidenceSignal | None:
        """Build `ConfidenceSignal(provider="local", ...)` from probabilities or entropy.

        Accepts either keyword arguments (`SignalFrom.local(entropy=0.12, entropy_max=2.0)`)
        or a mapping matching TypeScript (`SignalFrom.local({"tokenProbabilities": [...]})`).
        """
        probs_in: Any = token_probabilities
        ent_in: Any = entropy
        ent_max_in: Any = entropy_max

        if data is not None:
            if not isinstance(data, Mapping):
                return None
            if probs_in is None:
                probs_in = (
                    data.get("token_probabilities")
                    if "token_probabilities" in data
                    else data.get("tokenProbabilities")
                )
            if ent_in is None:
                ent_in = data.get("entropy")
            if ent_max_in is None:
                ent_max_in = (
                    data.get("entropy_max") if "entropy_max" in data else data.get("entropyMax")
                )

        if probs_in is not None:
            if (
                not isinstance(probs_in, Sequence)
                or isinstance(probs_in, (str, bytes))
                or not probs_in
            ):
                return None
            probs_clean: list[float] = []
            for p in probs_in:
                if not _is_valid_number(p) or not (0.0 <= float(p) <= 1.0):
                    return None
                probs_clean.append(float(p))
            return ConfidenceSignal(provider="local", token_probabilities=probs_clean)

        if ent_in is not None:
            if not _is_valid_number(ent_in) or float(ent_in) < 0.0:
                return None
            clean_max: float | None = None
            if ent_max_in is not None:
                if not _is_valid_number(ent_max_in) or float(ent_max_in) <= 0.0:
                    return None
                clean_max = float(ent_max_in)
            return ConfidenceSignal(
                provider="local",
                entropy=float(ent_in),
                entropy_max=clean_max,
            )

        return None


class ConfidenceFrom:
    """Dev-mode scalar score helpers mirroring `LeluClient.confidenceFrom`."""

    @staticmethod
    def openai(response: Any) -> float | None:
        logprobs = _extract_openai_logprobs(response)
        if not logprobs:
            return None
        avg = sum(logprobs) / len(logprobs)
        return max(0.0, min(1.0, math.exp(avg)))

    @staticmethod
    def anthropic(_response: Any) -> None:
        return None

    @staticmethod
    def bedrock(response: Any) -> float | None:
        logprobs = _extract_bedrock_logprobs(response)
        if logprobs:
            avg = sum(logprobs) / len(logprobs)
            return max(0.0, min(1.0, math.exp(avg)))
        probs = _extract_bedrock_probabilities(response)
        if probs:
            return max(0.0, min(1.0, sum(probs) / len(probs)))
        return None


signal_from = SignalFrom
confidence_from = ConfidenceFrom
