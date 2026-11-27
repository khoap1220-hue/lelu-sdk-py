"""Deterministic unit and strict-engine conformance tests for `lelu-sdk-py` (`Lelu-ai/lelu#121`)."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from lelu_sdk import (
    LELU_CLOUD_URL,
    AgentContext,
    AuthEngineError,
    AuthorizeRequest,
    ConfidenceSignal,
    LeluClient,
    LocalEngineInfo,
    SignalFrom,
    SimulatorTraceItem,
    SyncLeluClient,
    build_authorize_body,
    discover_local_engine,
    lelu,
    redact_secrets,
)


# ---------------------------------------------------------------------------
# Stateful Strict Mock Lelu Engine (mirrors server.go + confidence/extract.go)
# ---------------------------------------------------------------------------
class StrictMockLeluEngine:
    """In-memory strict Lelu engine implementing `resolveConfidence` & `ExtractScore`.

    Defaults match a production Lelu engine (`allow_unverified_confidence=False`,
    `missing_signal_mode="deny"`):
    - Policy `deny` actions (`delete_*`, `drop_*`) are always denied first.
    - Without `confidence_signal` (even if self-reported `confidence` is sent!),
      `missing_signal_mode` decides (`deny` -> `allowed=False`, `review` -> queued).
    - With a valid `confidence_signal`, extracts score exactly like `extract.go`
      and applies the 4-band confidence gate (`>=0.90` allow, `0.70..0.89` review,
      `0.50..0.69` `read_only` downgrade, `<0.50` hard deny).
    """

    def __init__(
        self,
        *,
        allow_unverified_confidence: bool = False,
        missing_signal_mode: str = "deny",
    ) -> None:
        self.allow_unverified_confidence = allow_unverified_confidence
        self.missing_signal_mode = missing_signal_mode
        self.requests: list[dict[str, Any]] = []
        self.reviews: dict[str, dict[str, Any]] = {}
        self._seq = 0

    @staticmethod
    def _fingerprint_effect(payload: dict[str, Any]) -> str:
        # Mirrors server.go: approval binds actor, tenant, action, resource,
        # args, acting_for, scope — deliberately excluding confidence fields.
        canonical = {
            "actor": payload.get("actor") or "",
            "tenant_id": payload.get("tenant_id") or "",
            "action": payload.get("action") or "",
            "resource": payload.get("resource") or {},
            "args": payload.get("args") or {},
            "acting_for": payload.get("acting_for") or "",
            "scope": payload.get("scope") or "",
        }
        raw = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _extract_engine_score(sig: dict[str, Any]) -> float:
        provider = sig.get("provider")
        if provider == "anthropic":
            raise ValueError("Anthropic models cannot yield a verified signal")
        if provider == "openai":
            lps = sig.get("token_logprobs")
            if not isinstance(lps, list) or not lps:
                raise ValueError("token_logprobs cannot be empty")
            return sum(max(0.0, min(1.0, math.exp(float(v)))) for v in lps) / len(lps)
        if provider == "bedrock":
            lps = sig.get("token_logprobs")
            if isinstance(lps, list) and lps:
                return sum(max(0.0, min(1.0, math.exp(float(v)))) for v in lps) / len(lps)
            probs = sig.get("token_probabilities")
            if isinstance(probs, list) and probs:
                return sum(float(p) for p in probs) / len(probs)
            raise ValueError("bedrock requires token_logprobs or token_probabilities")
        if provider == "local":
            probs = sig.get("token_probabilities")
            if isinstance(probs, list) and probs:
                return sum(float(p) for p in probs) / len(probs)
            if "entropy" in sig and sig["entropy"] is not None:
                ent = float(sig["entropy"])
                max_ent = float(sig["entropy_max"]) if sig.get("entropy_max") else 1.0
                return max(0.0, min(1.0, 1.0 - (ent / max_ent)))
            raise ValueError("local requires token_probabilities or entropy")
        raise ValueError(f"unsupported confidence provider {provider!r}")

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/healthz":
            return httpx.Response(200, json={"status": "ok", "version": "0.3.0"})

        if request.method == "POST" and path == "/v1/agent/authorize":
            body = json.loads(request.content.decode("utf-8"))
            self.requests.append(body)
            self._seq += 1
            trace_id = f"trace-{self._seq}"
            action = str(body.get("action") or "")

            # 1. Policy deny precedes missing-signal handling (`missing_signal_policy_test.go`)
            if action.startswith(("delete_", "drop_")):
                return httpx.Response(
                    200,
                    json={
                        "allowed": False,
                        "requires_human_review": False,
                        "reason": "Destructive operations are blocked by policy.",
                        "trace_id": trace_id,
                        "confidence_used": 0.0,
                        "provider_signal_present": False,
                    },
                )

            # 2. Resolve confidence (`server.go#resolveConfidence`)
            sig = body.get("confidence_signal")
            score = 0.0
            missing_signal = True
            provider_signal_present = False
            if sig is not None:
                try:
                    score = self._extract_engine_score(sig)
                except ValueError as exc:
                    return httpx.Response(400, json={"error": f"confidence: {exc}"})
                missing_signal = False
                provider_signal_present = True
            elif self.allow_unverified_confidence and body.get("confidence") is not None:
                score = float(body["confidence"])
                missing_signal = False

            if missing_signal:
                hint = " — pass a confidence_signal derived from your LLM provider's response"
                if self.missing_signal_mode == "review":
                    rev_id = f"rev-{self._seq}"
                    self.reviews[rev_id] = {
                        "id": rev_id,
                        "status": "pending",
                        "actor": body.get("actor") or "",
                        "action": action,
                        "fingerprint": self._fingerprint_effect(body),
                        "redeemed": False,
                    }
                    return httpx.Response(
                        200,
                        json={
                            "allowed": False,
                            "requires_human_review": True,
                            "review_id": rev_id,
                            "reason": (
                                "no confidence signal detected; routed to human review" + hint
                            ),
                            "trace_id": trace_id,
                            "confidence_used": 0.0,
                            "provider_signal_present": False,
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "allowed": False,
                        "requires_human_review": False,
                        "reason": "no confidence signal detected; request denied" + hint,
                        "trace_id": trace_id,
                        "confidence_used": 0.0,
                        "provider_signal_present": False,
                    },
                )

            # 3. Confidence-Aware Gate (`confidence/confidence.go#Evaluate`)
            pct = f"{score * 100:.0f}%"
            if score >= 0.90:
                return httpx.Response(
                    200,
                    json={
                        "allowed": True,
                        "requires_human_review": False,
                        "reason": f"confidence {pct} meets full-permission threshold (90%)",
                        "trace_id": trace_id,
                        "confidence_used": score,
                        "provider_signal_present": provider_signal_present,
                    },
                )
            if score >= 0.70:
                rev_id = f"rev-{self._seq}"
                self.reviews[rev_id] = {
                    "id": rev_id,
                    "status": "pending",
                    "actor": body.get("actor") or "",
                    "action": action,
                    "fingerprint": self._fingerprint_effect(body),
                    "redeemed": False,
                }
                return httpx.Response(
                    200,
                    json={
                        "allowed": False,
                        "requires_human_review": True,
                        "review_id": rev_id,
                        "reason": f"confidence {pct} requires human approval (threshold 90%)",
                        "trace_id": trace_id,
                        "confidence_used": score,
                        "provider_signal_present": provider_signal_present,
                    },
                )
            if score >= 0.50:
                return httpx.Response(
                    200,
                    json={
                        "allowed": True,
                        "requires_human_review": False,
                        "downgraded_scope": "read_only",
                        "effective_scope": "read_only",
                        "reason": f"confidence {pct} downgraded to read_only (threshold 70%)",
                        "trace_id": trace_id,
                        "confidence_used": score,
                        "provider_signal_present": provider_signal_present,
                    },
                )
            return httpx.Response(
                200,
                json={
                    "allowed": False,
                    "requires_human_review": False,
                    "reason": f"confidence {score * 100:.0f}% is below hard-deny threshold (50%)",
                    "trace_id": trace_id,
                    "confidence_used": score,
                    "provider_signal_present": provider_signal_present,
                },
            )

        if path.startswith("/v1/queue/"):
            parts = [p for p in path.split("/") if p]
            # ["v1", "queue", review_id, action]
            rev_id = parts[2]
            op = parts[3] if len(parts) > 3 else ""
            item = self.reviews.get(rev_id)
            if item is None:
                return httpx.Response(404, json={"error": "review item not found"})

            if request.method == "GET" and op == "wait":
                code = 408 if item["status"] == "pending" else 200
                return httpx.Response(
                    code,
                    json={
                        "id": rev_id,
                        "status": item["status"],
                        "actor": item["actor"],
                        "action": item["action"],
                    },
                )
            if request.method == "POST" and op == "approve":
                item["status"] = "approved"
                return httpx.Response(200, json={"success": True})
            if request.method == "POST" and op == "deny":
                item["status"] = "denied"
                return httpx.Response(200, json={"success": True})
            if request.method == "POST" and op == "redeem":
                body = json.loads(request.content.decode("utf-8"))
                self.requests.append(body)
                if item["status"] != "approved":
                    return httpx.Response(
                        403,
                        json={
                            "allowed": False,
                            "reason": f"review is {item['status']}",
                            "review_id": rev_id,
                        },
                    )
                if item["redeemed"]:
                    return httpx.Response(
                        403,
                        json={
                            "allowed": False,
                            "reason": "approval already spent",
                            "review_id": rev_id,
                        },
                    )
                if self._fingerprint_effect(body) != item["fingerprint"]:
                    return httpx.Response(
                        403,
                        json={
                            "allowed": False,
                            "reason": "payload does not match what was approved",
                            "review_id": rev_id,
                        },
                    )
                item["redeemed"] = True
                return httpx.Response(
                    200,
                    json={
                        "allowed": True,
                        "reason": "payload matches approved request",
                        "review_id": rev_id,
                        "trace_id": "trace-redeem",
                    },
                )

        return httpx.Response(404, json={"error": "not found"})

    def async_transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle_request)

    def sync_transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle_request)


# ---------------------------------------------------------------------------
# 1. Strict Engine End-to-End Tests (`Lelu-ai/lelu#121` Core Requirement)
# ---------------------------------------------------------------------------


async def test_strict_engine_rejects_requests_without_confidence_signal() -> None:
    engine = StrictMockLeluEngine()
    async with LeluClient(
        base_url="http://localhost:8080", transport=engine.async_transport()
    ) as client:
        decision = await client.authorize(
            AuthorizeRequest(tool="invoice:create", actor="billing_bot")
        )

    assert decision.allowed is False
    assert decision.decision == "deny"
    assert decision.provider_signal_present is False
    assert "no confidence signal detected" in decision.reason
    assert "confidence_signal" not in engine.requests[0]


async def test_strict_engine_ignores_unverified_scalar_confidence_without_signal() -> None:
    """Audit S7 core bug: self-reported `confidence=0.99` alone still fails strict mode."""
    engine = StrictMockLeluEngine(allow_unverified_confidence=False, missing_signal_mode="deny")
    async with LeluClient(
        base_url="http://localhost:8080", transport=engine.async_transport()
    ) as client:
        decision = await client.authorize(
            AuthorizeRequest(
                tool="invoice:create",
                actor="billing_bot",
                context=AgentContext(confidence=0.99),
            )
        )

    assert decision.allowed is False
    assert decision.decision == "deny"
    assert decision.provider_signal_present is False
    assert "no confidence signal detected" in decision.reason


async def test_strict_engine_allows_high_confidence_openai_signal() -> None:
    engine = StrictMockLeluEngine()
    openai_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                logprobs=SimpleNamespace(
                    content=[
                        SimpleNamespace(logprob=-0.02),
                        SimpleNamespace(logprob=-0.04),
                    ]
                )
            )
        ]
    )
    sig = LeluClient.signal_from.openai(openai_resp)
    assert sig is not None

    async with LeluClient(
        base_url="http://localhost:8080", transport=engine.async_transport()
    ) as client:
        decision = await client.authorize(
            AuthorizeRequest(
                tool="invoice:create",
                actor="billing_bot",
                context=AgentContext(confidence_signal=sig),
            )
        )

    assert decision.allowed is True
    assert decision.is_clean_allow is True
    assert decision.provider_signal_present is True
    assert decision.confidence_used > 0.90
    assert engine.requests[0]["confidence_signal"] == {
        "provider": "openai",
        "token_logprobs": [-0.02, -0.04],
    }


async def test_strict_engine_four_band_gating_with_bedrock_and_local_signals() -> None:
    engine = StrictMockLeluEngine()
    async with LeluClient(
        base_url="http://localhost:8080", transport=engine.async_transport()
    ) as client:
        # 1. Bedrock Cohere token_likelihoods (~0.80 -> human_review)
        bedrock_sig = LeluClient.signal_from.bedrock(
            {
                "generations": [
                    {"token_likelihoods": [{"likelihood": -0.20}, {"likelihood": -0.24}]}
                ]
            }
        )
        assert bedrock_sig is not None
        review_dec = await client.authorize(
            AuthorizeRequest(
                tool="refund:issue",
                actor="billing_bot",
                context=AgentContext(confidence_signal=bedrock_sig),
            )
        )
        assert review_dec.decision == "human_review"
        assert review_dec.requires_human_review is True
        assert review_dec.review_id == "rev-1"
        assert review_dec.provider_signal_present is True

        # 2. Local entropy signal (1 - 0.80/2.0 = 0.60 -> read_only scope downgrade)
        local_downgrade = LeluClient.signal_from.local(entropy=0.80, entropy_max=2.0)
        assert local_downgrade is not None
        downgrade_dec = await client.authorize(
            AuthorizeRequest(
                tool="ledger:sync",
                actor="billing_bot",
                context=AgentContext(signal=local_downgrade),  # TS alias `signal=`
            )
        )
        assert downgrade_dec.allowed is True
        assert downgrade_dec.downgraded_scope == "read_only"
        assert downgrade_dec.is_clean_allow is False

        # 3. Local token_probabilities (< 0.50 -> hard deny)
        local_low = LeluClient.signal_from.local(token_probabilities=[0.25, 0.35])
        assert local_low is not None
        deny_dec = await client.authorize(
            AuthorizeRequest(
                tool="ledger:sync",
                actor="billing_bot",
                context=AgentContext(confidence_signal=local_low),
            )
        )
        assert deny_dec.allowed is False
        assert deny_dec.decision == "deny"


async def test_policy_deny_stays_deny_without_signal_even_in_review_mode() -> None:
    """Mirrors `engine/internal/server/missing_signal_policy_test.go`."""
    engine = StrictMockLeluEngine(missing_signal_mode="review")
    async with LeluClient(
        base_url="http://localhost:8080", transport=engine.async_transport()
    ) as client:
        decision = await client.authorize(
            AuthorizeRequest(tool="delete_table", actor="billing_bot")
        )

    assert decision.allowed is False
    assert decision.requires_human_review is False
    assert decision.review_id is None


# ---------------------------------------------------------------------------
# 2. Provider Builder Helpers (`openai`, `anthropic`, `bedrock`, `local`)
# ---------------------------------------------------------------------------


def test_signal_from_openai_supports_dict_and_returns_none_without_logprobs() -> None:
    sig = SignalFrom.openai(
        {"choices": [{"logprobs": {"content": [{"logprob": -0.01}, {"logprob": -0.03}]}}]}
    )
    assert sig is not None
    assert sig.provider == "openai"
    assert sig.token_logprobs == [-0.01, -0.03]
    assert sig.extract_score() > 0.95

    assert SignalFrom.openai({"choices": [{"logprobs": None}]}) is None
    assert SignalFrom.openai({"choices": [{}]}) is None
    assert SignalFrom.openai({}) is None
    assert SignalFrom.openai(None) is None


def test_signal_from_anthropic_always_none_and_schema_rejects_anthropic() -> None:
    assert SignalFrom.anthropic({"content": [{"text": "hi"}]}) is None
    assert LeluClient.confidence_from.anthropic({"anything": True}) is None

    with pytest.raises(ValidationError):
        ConfidenceSignal(provider="anthropic", token_logprobs=[-0.1])  # type: ignore[arg-type]


def test_signal_from_bedrock_variants_and_claude_null_handling() -> None:
    # Raw logprobs array
    s1 = SignalFrom.bedrock({"logprobs": [-0.05, -0.10]})
    assert s1 is not None
    assert s1.provider == "bedrock"
    assert s1.token_logprobs == [-0.05, -0.10]
    assert s1.to_wire_dict() == {"provider": "bedrock", "token_logprobs": [-0.05, -0.10]}

    # Object-style Cohere generations
    cohere_obj = SimpleNamespace(
        generations=[
            SimpleNamespace(
                token_likelihoods=[
                    SimpleNamespace(likelihood=-0.02),
                    SimpleNamespace(likelihood=-0.06),
                ]
            )
        ]
    )
    s2 = SignalFrom.bedrock(cohere_obj)
    assert s2 is not None
    assert s2.token_logprobs == [-0.02, -0.06]

    # Bedrock model exposing token_probabilities
    s3 = SignalFrom.bedrock({"token_probabilities": [0.94, 0.96]})
    assert s3 is not None
    assert s3.token_probabilities == [0.94, 0.96]
    assert s3.to_wire_dict() == {"provider": "bedrock", "token_probabilities": [0.94, 0.96]}

    # Claude on Bedrock (no token-level logprobs) -> None
    assert SignalFrom.bedrock({"generations": [{"token_likelihoods": None}]}) is None
    assert SignalFrom.bedrock({}) is None


def test_signal_from_local_kwargs_and_ts_camel_case_dict() -> None:
    s_probs = SignalFrom.local({"tokenProbabilities": [0.92, 0.95]})
    assert s_probs is not None
    assert s_probs.to_wire_dict() == {
        "provider": "local",
        "token_probabilities": [0.92, 0.95],
    }

    s_ent = SignalFrom.local({"entropy": 0.15, "entropyMax": 2.5})
    assert s_ent is not None
    assert s_ent.to_wire_dict() == {
        "provider": "local",
        "entropy": 0.15,
        "entropy_max": 2.5,
    }
    assert math.isclose(s_ent.extract_score(), 1.0 - (0.15 / 2.5))

    assert SignalFrom.local({}) is None
    assert SignalFrom.local() is None


def test_confidence_from_scalar_helpers_match_sdk_contract() -> None:
    openai_score = LeluClient.confidence_from.openai(
        {"choices": [{"logprobs": {"content": [{"logprob": -0.02}, {"logprob": -0.04}]}}]}
    )
    assert openai_score is not None and 0.90 < openai_score <= 1.0
    assert LeluClient.confidence_from.openai({}) is None

    bedrock_score = LeluClient.confidence_from.bedrock({"logprobs": [-0.05, -0.10]})
    assert bedrock_score is not None and 0.85 < bedrock_score <= 1.0
    assert LeluClient.confidence_from.bedrock({}) is None


# ---------------------------------------------------------------------------
# 3. Validation Guards (Finite Floats, Bounds, Alias Parity, Simulator)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"provider": "openai"},
        {"provider": "openai", "token_logprobs": []},
        {"provider": "openai", "token_logprobs": [float("nan")]},
        {"provider": "openai", "token_logprobs": [float("-inf")]},
        {"provider": "bedrock"},
        {"provider": "bedrock", "token_probabilities": [1.2]},
        {"provider": "bedrock", "token_probabilities": [-0.01]},
        {"provider": "local"},
        {"provider": "local", "entropy": -0.1},
        {"provider": "local", "entropy": 0.2, "entropy_max": 0.0},
        {"provider": "local", "entropy": float("inf")},
    ],
)
def test_confidence_signal_rejects_malformed_or_non_finite_inputs(
    bad_kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        ConfidenceSignal(**bad_kwargs)


def test_agent_context_supports_both_confidence_signal_and_signal_aliases() -> None:
    sig = ConfidenceSignal(provider="openai", token_logprobs=[-0.03])
    ctx_py = AgentContext(confidence_signal=sig, acting_for="user-1")
    ctx_ts = AgentContext(signal=sig, actingFor="user-1")  # type: ignore[call-arg]

    assert ctx_py.confidence_signal == sig
    assert ctx_py.signal == sig
    assert ctx_ts.confidence_signal == sig
    assert ctx_ts.acting_for == "user-1"

    with pytest.raises(ValidationError):
        AgentContext(confidence=float("nan"))


def test_simulator_trace_item_serializes_confidence_signal() -> None:
    sig = ConfidenceSignal(provider="local", entropy=0.05, entropy_max=1.0)
    trace = SimulatorTraceItem(
        kind="agent",
        tenant_id="default",
        actor="billing_bot",
        action="refund:issue",
        confidence_signal=sig,
    )
    wire = trace.to_wire_dict()
    assert wire["confidence_signal"] == {
        "provider": "local",
        "entropy": 0.05,
        "entropy_max": 1.0,
    }


# ---------------------------------------------------------------------------
# 4. Approval Redemption & Fingerprint Consistency (`wait_and_redeem`)
# ---------------------------------------------------------------------------


async def test_wait_and_redeem_preserves_payload_fingerprint_and_blocks_tampering() -> None:
    engine = StrictMockLeluEngine()
    med_sig = ConfidenceSignal(provider="openai", token_logprobs=[-0.22, -0.25])  # ~0.79 -> review
    req = AuthorizeRequest(
        tool="refund:issue",
        actor="billing_bot",
        args={"amount_cents": 5000},
        resource={"invoice_id": "INV-42"},
        context=AgentContext(confidence_signal=med_sig, acting_for="cust-9"),
    )

    async with LeluClient(
        base_url="http://localhost:8080", transport=engine.async_transport()
    ) as client:
        decision = await client.authorize(req)
        assert decision.requires_human_review is True
        assert decision.review_id is not None

        # Approve as human reviewer
        ok = await client.approve_review(
            decision.review_id,
            resolved_by="alice",
            note="verified invoice",
            reviewer_key="lelu_rk_secret_reviewer",
        )
        assert ok is True

        # Tampered args must be refused with allowed=False (not an exception)
        tampered = req.model_copy(update={"args": {"amount_cents": 999999}})
        refused = await client.redeem_review(decision, tampered)
        assert refused.allowed is False
        assert "does not match" in refused.reason

        # Exact request redeems cleanly (even if confidence_signal was recomputed)
        recomputed_sig = ConfidenceSignal(provider="openai", token_logprobs=[-0.05])
        same_effect_req = req.model_copy(
            update={"context": AgentContext(confidence_signal=recomputed_sig, acting_for="cust-9")}
        )
        redeemed = await client.wait_and_redeem(decision, same_effect_req)
        assert redeemed.allowed is True

        # Single-use: second redemption of the same approval is refused
        replay = await client.redeem_review(decision, req)
        assert replay.allowed is False
        assert "already spent" in replay.reason


def test_build_authorize_body_matches_exact_wire_contract() -> None:
    sig = ConfidenceSignal(provider="bedrock", token_logprobs=[-0.04, -0.08])
    req = AuthorizeRequest(
        tool="email:send",
        actor="ops_agent",
        context=AgentContext(confidence_signal=sig, acting_for="u-1", scope="email:write"),
        args={"to": "ops@example.com"},
    )
    assert build_authorize_body(req) == {
        "action": "email:send",
        "actor": "ops_agent",
        "confidence_signal": {
            "provider": "bedrock",
            "token_logprobs": [-0.04, -0.08],
        },
        "acting_for": "u-1",
        "scope": "email:write",
        "args": {"to": "ops@example.com"},
    }


# ---------------------------------------------------------------------------
# 5. Zero-Config Local Discovery, Sync Client, Factory & Secret Redaction
# ---------------------------------------------------------------------------


def test_local_engine_discovery_and_no_silent_cloud_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LELU_BASE_URL", raising=False)
    monkeypatch.delenv("LELU_API_KEY", raising=False)

    # Bare API key without base_url must NOT silently route to lelu-ai.com
    c_no_engine = LeluClient(api_key="lelu_sk_live_secret123", lelu_home=tmp_path)
    assert c_no_engine.base_url == "http://localhost:8080"

    # Explicit cloud URL opts into cloud
    c_cloud = LeluClient(
        base_url=LELU_CLOUD_URL, api_key="lelu_sk_live_secret123", lelu_home=tmp_path
    )
    assert c_cloud.base_url == "https://lelu-ai.com"

    # Live PID in ~/.lelu/engine.json is discovered automatically
    (tmp_path / "engine.json").write_text(
        json.dumps({"url": "http://127.0.0.1:54321/", "pid": os.getpid()}),
        encoding="utf-8",
    )
    (tmp_path / "engine.key").write_text("lelu_local_ephemeral999\n", encoding="utf-8")
    discovered = discover_local_engine(lelu_home=tmp_path)
    assert discovered.base_url == "http://127.0.0.1:54321"
    assert discovered.api_key == "lelu_local_ephemeral999"

    # Dead PID is ignored safely
    (tmp_path / "engine.json").write_text(
        json.dumps({"url": "http://127.0.0.1:54321", "pid": 2_000_000_000}),
        encoding="utf-8",
    )
    assert discover_local_engine(lelu_home=tmp_path).base_url is None


def test_sync_client_and_secret_redaction_guarantees() -> None:
    engine = StrictMockLeluEngine()
    sig = SignalFrom.local(token_probabilities=[0.95, 0.96])
    assert sig is not None

    with SyncLeluClient(
        base_url="http://localhost:8080",
        api_key="lelu_sk_supersecret_token_987654",
        transport=engine.sync_transport(),
    ) as sync_client:
        decision = sync_client.authorize(
            AuthorizeRequest(
                tool="report:read",
                actor="sync_worker",
                context=AgentContext(confidence_signal=sig),
            )
        )
        assert decision.allowed is True
        assert "lelu_sk_supersecret_token_987654" not in repr(sync_client)
        assert "[REDACTED]" in repr(sync_client)

    info = LocalEngineInfo(base_url="http://127.0.0.1:8080", api_key="lelu_local_secret123")
    assert "lelu_local_secret123" not in repr(info)

    err = AuthEngineError(
        "upstream failed with Authorization: Bearer lelu_sk_abc123456789",
        status=401,
        details="X-Lelu-Reviewer-Key: rev_secret_xyz",
    )
    assert "lelu_sk_abc123456789" not in str(err)
    assert "lelu_sk_abc123456789" not in repr(err)
    assert "rev_secret_xyz" not in (err.details or "")
    assert "[REDACTED]" in redact_secrets("Bearer my_raw_jwt_token_value_12345")


async def test_shared_lelu_instance_applies_default_actor_with_signal() -> None:
    engine = StrictMockLeluEngine()
    sig = SignalFrom.openai(
        {"choices": [{"logprobs": {"content": [{"logprob": -0.01}, {"logprob": -0.02}]}}]}
    )
    async with lelu(
        base_url="http://localhost:8080",
        actor="support_agent",
        transport=engine.async_transport(),
    ) as auth:
        res = await auth.authorize(
            tool="ticket:close",
            context=AgentContext(confidence_signal=sig),
        )
    assert res.allowed is True
    assert engine.requests[0]["actor"] == "support_agent"
    assert engine.requests[0]["confidence_signal"]["provider"] == "openai"
