"""Pydantic v2 models for Lelu strict-engine confidence signals and authorization."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .redact import redact_secrets

# Anthropic is intentionally excluded: Anthropic's API exposes no token-level
# logprobs or probabilities, and Lelu's engine rejects `provider="anthropic"`
# (`engine/internal/confidence/extract.go`).
ConfidenceProvider = Literal["openai", "bedrock", "local"]
DecisionLiteral = Literal["allow", "deny", "human_review", "compute"]


def _ensure_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")
    return float(value)


class ConfidenceSignal(BaseModel):
    """Raw token-level confidence data extracted by the Lelu engine (`Audit S7`).

    Mirrors `ConfidenceSignalSchema` in the TypeScript SDK and `confidence.Signal`
    in `engine/internal/confidence/extract.go`.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True, extra="forbid")

    provider: ConfidenceProvider
    token_logprobs: list[float] | None = Field(
        default=None,
        validation_alias=AliasChoices("token_logprobs", "tokenLogProbs"),
        description="Token log-probabilities (OpenAI or Bedrock logprob model families).",
    )
    token_probabilities: list[float] | None = Field(
        default=None,
        validation_alias=AliasChoices("token_probabilities", "tokenProbabilities"),
        description="Token probabilities in [0.0, 1.0] (Bedrock or local models).",
    )
    entropy: float | None = Field(
        default=None,
        description="Output-distribution entropy >= 0.0 (local models).",
    )
    entropy_max: float | None = Field(
        default=None,
        validation_alias=AliasChoices("entropy_max", "entropyMax"),
        description="Max entropy > 0.0 used to normalize `entropy` (defaults to 1.0 in engine).",
    )

    @field_validator("token_logprobs")
    @classmethod
    def _validate_logprobs(cls, values: list[float] | None) -> list[float] | None:
        if values is None:
            return None
        if not values:
            raise ValueError("token_logprobs cannot be empty when provided")
        return [_ensure_finite(v, "token_logprobs") for v in values]

    @field_validator("token_probabilities")
    @classmethod
    def _validate_probabilities(cls, values: list[float] | None) -> list[float] | None:
        if values is None:
            return None
        if not values:
            raise ValueError("token_probabilities cannot be empty when provided")
        checked: list[float] = []
        for v in values:
            fv = _ensure_finite(v, "token_probabilities")
            if not (0.0 <= fv <= 1.0):
                raise ValueError("token_probabilities values must be in [0.0, 1.0]")
            checked.append(fv)
        return checked

    @field_validator("entropy")
    @classmethod
    def _validate_entropy(cls, value: float | None) -> float | None:
        if value is None:
            return None
        fv = _ensure_finite(value, "entropy")
        if fv < 0.0:
            raise ValueError("entropy must be >= 0.0")
        return fv

    @field_validator("entropy_max")
    @classmethod
    def _validate_entropy_max(cls, value: float | None) -> float | None:
        if value is None:
            return None
        fv = _ensure_finite(value, "entropy_max")
        if fv <= 0.0:
            raise ValueError("entropy_max must be > 0.0")
        return fv

    @model_validator(mode="after")
    def _validate_provider_payload(self) -> ConfidenceSignal:
        if self.provider == "openai":
            if not self.token_logprobs:
                raise ValueError("provider 'openai' requires non-empty token_logprobs")
        elif self.provider == "bedrock":
            if not self.token_logprobs and not self.token_probabilities:
                raise ValueError(
                    "provider 'bedrock' requires non-empty token_logprobs or token_probabilities"
                )
        elif self.provider == "local":
            if not self.token_probabilities and self.entropy is None:
                raise ValueError(
                    "provider 'local' requires non-empty token_probabilities or entropy"
                )
        return self

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize into the exact snake_case `confidence_signal` JSON object expected by Go."""
        payload: dict[str, Any] = {"provider": self.provider}
        if self.token_logprobs is not None:
            payload["token_logprobs"] = list(self.token_logprobs)
        if self.token_probabilities is not None:
            payload["token_probabilities"] = list(self.token_probabilities)
        if self.entropy is not None:
            payload["entropy"] = self.entropy
        if self.entropy_max is not None:
            payload["entropy_max"] = self.entropy_max
        return payload

    def extract_score(self) -> float:
        """Compute the exact confidence score in [0.0, 1.0] per `confidence/extract.go`."""
        if self.provider == "openai":
            assert self.token_logprobs is not None
            return _score_from_logprobs(self.token_logprobs)
        if self.provider == "bedrock":
            if self.token_logprobs:
                return _score_from_logprobs(self.token_logprobs)
            assert self.token_probabilities is not None
            return sum(self.token_probabilities) / len(self.token_probabilities)
        if self.token_probabilities:
            return sum(self.token_probabilities) / len(self.token_probabilities)
        assert self.entropy is not None
        has_max = self.entropy_max is not None and self.entropy_max > 0
        max_ent = self.entropy_max if has_max else 1.0
        assert max_ent is not None
        norm = 1.0 - (self.entropy / max_ent)
        return max(0.0, min(1.0, norm))


def _score_from_logprobs(values: list[float]) -> float:
    total = 0.0
    for lp in values:
        p = math.exp(lp)
        total += max(0.0, min(1.0, p))
    return total / len(values)


class AgentContext(BaseModel):
    """Agent authorization context carrying a verified `confidence_signal`.

    Accepts both `confidence_signal=` (Pythonic / `Lelu-ai/lelu#121`) and
    `signal=` (TypeScript SDK parity) on construction.
    """

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    confidence_signal: ConfidenceSignal | None = Field(
        default=None,
        validation_alias=AliasChoices("confidence_signal", "signal"),
        description="Raw provider token/entropy signal evaluated directly by the Lelu engine.",
    )
    confidence: float | None = Field(
        default=None,
        description=(
            "Self-reported confidence in [0.0, 1.0]. Honored only when the engine runs "
            "with CONFIDENCE_ALLOW_UNVERIFIED=true; strict production engines ignore it."
        ),
    )
    acting_for: str | None = Field(
        default=None,
        validation_alias=AliasChoices("acting_for", "actingFor"),
        description="End-user identifier the agent acts on behalf of.",
    )
    scope: str | None = Field(default=None, description="Requested permission scope.")

    @field_validator("confidence")
    @classmethod
    def _validate_confidence(cls, value: float | None) -> float | None:
        if value is None:
            return None
        fv = _ensure_finite(value, "confidence")
        if not (0.0 <= fv <= 1.0):
            raise ValueError(f"confidence must be between 0.0 and 1.0, got {value}")
        return fv

    @property
    def signal(self) -> ConfidenceSignal | None:
        """TypeScript-SDK compatibility alias for `confidence_signal`."""
        return self.confidence_signal


class AuthorizeRequest(BaseModel):
    """Primary agent authorization request sent to `POST /v1/agent/authorize`."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    tool: str = Field(
        ..., min_length=1, max_length=128, description="Tool/action name to authorize."
    )
    actor: str | None = Field(default=None, description="Agent identity selecting `agent_scopes`.")
    context: AgentContext | None = Field(default=None, description="Structured agent context.")
    args: dict[str, Any] | None = Field(default=None, description="Structured tool arguments.")
    resource: dict[str, str] | None = Field(default=None, description="Target resource attributes.")
    tenant_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("tenant_id", "tenantId"),
        description="Optional tenant identifier.",
    )


class AuthDecision(BaseModel):
    """Engine authorization verdict returned by `POST /v1/agent/authorize`."""

    request_id: str = Field(
        default="",
        description="Trace correlation ID (`trace_id`), NOT a review-queue handle (`review_id`).",
    )
    tool: str
    decision: DecisionLiteral
    reason: str = ""
    confidence_used: float = 0.0
    provider_signal_present: bool = False
    effective_scope: str | None = None
    downgraded_scope: str | None = None
    safe_tool: str | None = None
    safe_args: dict[str, Any] | None = None
    review_id: str | None = None
    input_hash: str | None = None
    output_hash: str | None = None
    policy_digest: str | None = None
    shadow_mode: bool = False
    would_have_allowed: bool | None = None
    would_have_reason: str | None = None
    would_have_requires_human_review: bool | None = None

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    @property
    def requires_human_review(self) -> bool:
        return self.decision == "human_review"

    @property
    def computed(self) -> bool:
        return self.decision == "compute"

    @property
    def is_clean_allow(self) -> bool:
        """True only on an unrestricted `allow` with no scope downgrade or compute redirect."""
        return self.decision == "allow" and not self.downgraded_scope and not self.computed


class ReviewItem(BaseModel):
    """Human-in-the-loop review queue entry (`/v1/queue/{id}`)."""

    id: str
    tenant_id: str | None = None
    actor: str = ""
    action: str = ""
    resource: dict[str, str] | None = None
    confidence_score: float = 0.0
    reason: str = ""
    acting_for: str | None = None
    status: str = "pending"
    resolved_by: str | None = None
    resolution_note: str | None = None

    @property
    def pending(self) -> bool:
        return self.status == "pending"

    @property
    def approved(self) -> bool:
        return self.status == "approved"


class RedeemResult(BaseModel):
    """Single-use payload-bound approval redemption outcome (`/v1/queue/{id}/redeem`)."""

    allowed: bool = False
    reason: str = ""
    review_id: str = ""
    trace_id: str = ""


class SimulatorTraceItem(BaseModel):
    """Historical trace item supporting both `confidence_signal` and `confidence`."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    id: str | None = None
    kind: Literal["human", "agent"]
    tenant_id: str
    user_id: str | None = None
    actor: str | None = None
    action: str
    resource: dict[str, str] | None = None
    acting_for: str | None = None
    scope: str | None = None
    confidence: float | None = None
    confidence_signal: ConfidenceSignal | None = Field(
        default=None,
        validation_alias=AliasChoices("confidence_signal", "signal"),
    )

    def to_wire_dict(self) -> dict[str, Any]:
        payload = self.model_dump(exclude_none=True, exclude={"confidence_signal"})
        if self.confidence_signal is not None:
            payload["confidence_signal"] = self.confidence_signal.to_wire_dict()
        return payload


class AuthEngineError(Exception):
    """Raised on non-success Lelu engine HTTP responses (with automatic secret redaction)."""

    def __init__(self, message: str, status: int | None = None, details: Any = None) -> None:
        clean_message = redact_secrets(str(message))
        super().__init__(clean_message)
        self.status = status
        self.details = redact_secrets(str(details)) if details is not None else None

    def __repr__(self) -> str:
        return f"AuthEngineError(message={str(self)!r}, status={self.status!r})"
