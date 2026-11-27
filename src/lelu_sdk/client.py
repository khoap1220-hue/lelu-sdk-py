"""Async and sync Lelu engine clients with `confidence_signal` wire serialization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from .local import discover_local_engine
from .models import (
    AuthDecision,
    AuthEngineError,
    AuthorizeRequest,
    DecisionLiteral,
    RedeemResult,
    ReviewItem,
)
from .signals import ConfidenceFrom, SignalFrom

LELU_CLOUD_URL = "https://lelu-ai.com"
DEFAULT_LOCAL_URL = "http://localhost:8080"


def _resolve_endpoint_and_key(
    base_url: str | None,
    api_key: str | None,
    lelu_home: Path | str | None = None,
) -> tuple[str, str | None]:
    """Resolve `(base_url, api_key)` without ever silently routing a bare key to cloud."""
    resolved_url = base_url or os.environ.get("LELU_BASE_URL")
    env_key = os.environ.get("LELU_API_KEY")

    if resolved_url is None:
        local = discover_local_engine(lelu_home=lelu_home)
        if local.base_url:
            resolved_url = local.base_url
            resolved_key = api_key or local.api_key or env_key
        else:
            resolved_url = DEFAULT_LOCAL_URL
            resolved_key = api_key or env_key
    else:
        resolved_key = api_key or env_key

    return resolved_url.rstrip("/"), resolved_key


def _reviewer_headers(reviewer_key: str | None) -> dict[str, str] | None:
    return {"X-Lelu-Reviewer-Key": reviewer_key} if reviewer_key else None


def build_authorize_body(req: AuthorizeRequest) -> dict[str, Any]:
    """Build the canonical `/v1/agent/authorize` & `/v1/queue/{id}/redeem` JSON payload.

    Shared by `authorize()` and `redeem_review()` so the engine's approval-binding
    payload fingerprint stays byte-for-byte consistent across both endpoints.
    Omits `confidence_signal` and `confidence` when unset so the engine's
    `MissingSignalMode` decides instead of fabricating a score.
    """
    body: dict[str, Any] = {"action": req.tool}
    if req.actor:
        body["actor"] = req.actor
    ctx = req.context
    if ctx is not None:
        if ctx.confidence_signal is not None:
            body["confidence_signal"] = ctx.confidence_signal.to_wire_dict()
        if ctx.confidence is not None:
            body["confidence"] = ctx.confidence
        if ctx.acting_for:
            body["acting_for"] = ctx.acting_for
        if ctx.scope:
            body["scope"] = ctx.scope
    if req.args is not None:
        body["args"] = req.args
    if req.resource:
        body["resource"] = req.resource
    if req.tenant_id:
        body["tenant_id"] = req.tenant_id
    return body


def _parse_authorize_decision(tool: str, data: dict[str, Any]) -> AuthDecision:
    # Check `compute` and `requires_human_review` strictly before `allowed`
    # so compute redirects or human-review pauses never invert enforcement.
    decision: DecisionLiteral
    if data.get("compute"):
        decision = "compute"
    elif data.get("requires_human_review"):
        decision = "human_review"
    elif data.get("allowed"):
        decision = "allow"
    else:
        decision = "deny"

    return AuthDecision(
        request_id=str(data.get("trace_id") or ""),
        tool=tool,
        decision=decision,
        reason=str(data.get("reason") or ""),
        confidence_used=float(data.get("confidence_used") or 0.0),
        provider_signal_present=bool(data.get("provider_signal_present", False)),
        effective_scope=data.get("effective_scope"),
        downgraded_scope=data.get("downgraded_scope"),
        safe_tool=data.get("safe_tool"),
        safe_args=data.get("safe_args"),
        review_id=data.get("review_id"),
        input_hash=data.get("input_hash"),
        output_hash=data.get("output_hash"),
        policy_digest=data.get("policy_digest"),
        shadow_mode=bool(data.get("shadow_mode", False)),
        would_have_allowed=data.get("would_have_allowed"),
        would_have_reason=data.get("would_have_reason"),
        would_have_requires_human_review=data.get("would_have_requires_human_review"),
    )


def _review_id_of(review: str | AuthDecision) -> str:
    if isinstance(review, str):
        clean = review.strip()
        if not clean:
            raise ValueError("review_id cannot be empty")
        return clean
    if not review.review_id:
        raise ValueError(
            f"this decision has no review_id — only a human_review decision can be redeemed "
            f"(got decision={review.decision!r}). Note request_id is the trace ID."
        )
    return review.review_id


def _raise_for_engine_error(resp: httpx.Response) -> None:
    if not resp.is_error:
        return
    try:
        payload = resp.json()
        detail = payload.get("error", resp.text) if isinstance(payload, dict) else resp.text
    except Exception:
        detail = resp.text
    raise AuthEngineError(message=str(detail), status=resp.status_code, details=resp.text)


class LeluClient:
    """Async client for the Lelu authorization engine (`httpx.AsyncClient`)."""

    signal_from = SignalFrom
    confidence_from = ConfidenceFrom

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float = 5.0,
        lelu_home: Path | str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_url, resolved_key = _resolve_endpoint_and_key(
            base_url, api_key, lelu_home=lelu_home
        )
        self._base_url = resolved_url
        self._has_api_key = bool(resolved_key)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        self._client = httpx.AsyncClient(
            base_url=resolved_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    def __repr__(self) -> str:
        auth_state = "'[REDACTED]'" if self._has_api_key else "None"
        return f"LeluClient(base_url={self._base_url!r}, api_key={auth_state})"

    async def __aenter__(self) -> LeluClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    async def authorize(self, req: AuthorizeRequest) -> AuthDecision:
        """Evaluate an agent tool call against `/v1/agent/authorize`."""
        resp = await self._client.post("/v1/agent/authorize", json=build_authorize_body(req))
        _raise_for_engine_error(resp)
        return _parse_authorize_decision(req.tool, resp.json())

    async def is_healthy(self) -> bool:
        """Probe `/healthz` on the target Lelu engine."""
        try:
            resp = await self._client.get("/healthz")
            return resp.is_success
        except httpx.HTTPError:
            return False

    async def wait_review(self, review_id: str, timeout_ms: int = 30_000) -> ReviewItem:
        """Long-poll `/v1/queue/{review_id}/wait` until resolved or `timeout_ms` elapses."""
        resp = await self._client.get(
            f"/v1/queue/{review_id}/wait",
            params={"timeout_ms": str(timeout_ms)},
            timeout=(timeout_ms / 1000.0) + 10.0,
        )
        if resp.status_code not in (200, 408):
            _raise_for_engine_error(resp)
        return ReviewItem(**resp.json())

    async def approve_review(
        self,
        review_id: str,
        resolved_by: str = "",
        note: str = "",
        *,
        reviewer_key: str | None = None,
    ) -> bool:
        resp = await self._client.post(
            f"/v1/queue/{review_id}/approve",
            json={"resolved_by": resolved_by, "note": note},
            headers=_reviewer_headers(reviewer_key),
        )
        _raise_for_engine_error(resp)
        return bool(resp.json().get("success"))

    async def deny_review(
        self,
        review_id: str,
        resolved_by: str = "",
        note: str = "",
        *,
        reviewer_key: str | None = None,
    ) -> bool:
        resp = await self._client.post(
            f"/v1/queue/{review_id}/deny",
            json={"resolved_by": resolved_by, "note": note},
            headers=_reviewer_headers(reviewer_key),
        )
        _raise_for_engine_error(resp)
        return bool(resp.json().get("success"))

    async def redeem_review(
        self, review: str | AuthDecision, req: AuthorizeRequest
    ) -> RedeemResult:
        """Redeem a human approval against the exact request payload."""
        review_id = _review_id_of(review)
        resp = await self._client.post(
            f"/v1/queue/{review_id}/redeem",
            json=build_authorize_body(req),
        )
        if resp.status_code not in (200, 403):
            _raise_for_engine_error(resp)
        return RedeemResult(**resp.json())

    async def wait_and_redeem(
        self,
        review: str | AuthDecision,
        req: AuthorizeRequest,
        timeout_ms: int = 30_000,
    ) -> RedeemResult:
        """Wait for human resolution and redeem against `req` in one call."""
        review_id = _review_id_of(review)
        item = await self.wait_review(review_id, timeout_ms=timeout_ms)
        if item.pending:
            return RedeemResult(
                allowed=False,
                reason=f"still pending after {timeout_ms}ms",
                review_id=review_id,
            )
        if not item.approved:
            return RedeemResult(
                allowed=False,
                reason=f"review was {item.status}",
                review_id=review_id,
            )
        return await self.redeem_review(review_id, req)


class SyncLeluClient:
    """Synchronous counterpart to `LeluClient` (`httpx.Client`) for non-async runtimes."""

    signal_from = SignalFrom
    confidence_from = ConfidenceFrom

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float = 5.0,
        lelu_home: Path | str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_url, resolved_key = _resolve_endpoint_and_key(
            base_url, api_key, lelu_home=lelu_home
        )
        self._base_url = resolved_url
        self._has_api_key = bool(resolved_key)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if resolved_key:
            headers["Authorization"] = f"Bearer {resolved_key}"

        self._client = httpx.Client(
            base_url=resolved_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    @property
    def base_url(self) -> str:
        return self._base_url

    def __repr__(self) -> str:
        auth_state = "'[REDACTED]'" if self._has_api_key else "None"
        return f"SyncLeluClient(base_url={self._base_url!r}, api_key={auth_state})"

    def __enter__(self) -> SyncLeluClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def authorize(self, req: AuthorizeRequest) -> AuthDecision:
        resp = self._client.post("/v1/agent/authorize", json=build_authorize_body(req))
        _raise_for_engine_error(resp)
        return _parse_authorize_decision(req.tool, resp.json())


class LeluInstance:
    """Shared app-level Lelu wrapper applying a default `actor`."""

    signal_from = SignalFrom
    confidence_from = ConfidenceFrom

    def __init__(self, api: LeluClient, actor: str | None = None) -> None:
        self.api = api
        self.actor = actor

    async def authorize(
        self, req: AuthorizeRequest | None = None, /, **kwargs: Any
    ) -> AuthDecision:
        if req is None:
            req = AuthorizeRequest(**kwargs)
        elif kwargs:
            raise TypeError("pass either an AuthorizeRequest or keyword fields, not both")
        if req.actor is None and self.actor is not None:
            req = req.model_copy(update={"actor": self.actor})
        return await self.api.authorize(req)

    async def wait_and_redeem(
        self,
        review: str | AuthDecision,
        req: AuthorizeRequest | None = None,
        /,
        timeout_ms: int = 30_000,
        **kwargs: Any,
    ) -> RedeemResult:
        if req is None:
            req = AuthorizeRequest(**kwargs)
        elif kwargs:
            raise TypeError("pass either an AuthorizeRequest or keyword fields, not both")
        if req.actor is None and self.actor is not None:
            req = req.model_copy(update={"actor": self.actor})
        return await self.api.wait_and_redeem(review, req, timeout_ms=timeout_ms)

    async def aclose(self) -> None:
        await self.api.aclose()

    async def __aenter__(self) -> LeluInstance:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()


def lelu(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    actor: str | None = None,
    timeout: float = 5.0,
    lelu_home: Path | str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LeluInstance:
    """Create a shared `LeluInstance` with local-first zero-config discovery."""
    client = LeluClient(
        base_url=base_url,
        api_key=api_key,
        timeout=timeout,
        lelu_home=lelu_home,
        transport=transport,
    )
    return LeluInstance(client, actor=actor)
