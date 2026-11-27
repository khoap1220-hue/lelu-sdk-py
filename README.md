# lelu-sdk-py

Clean-room Python 3.10+ core client and verified `confidence_signal` builders for [Lelu](https://github.com/Lelu-ai/lelu), addressing [`Lelu-ai/lelu#121`](https://github.com/Lelu-ai/lelu/issues/121) (`Audit reference: S7`).

## Why `confidence_signal` Matters (`Audit S7`)

When the Lelu Go engine runs in its default strict configuration (`CONFIDENCE_ALLOW_UNVERIFIED=false`, `CONFIDENCE_MISSING_MODE=deny`), self-reported `AgentContext(confidence=0.95)` floats are ignored (`engine/internal/server/server.go#resolveConfidence`). Without a structured `confidence_signal` payload on `POST /v1/agent/authorize`, every non-denied action falls into `decisionForMissingSignal` and is rejected.

`lelu-sdk-py` adds:

1. **`ConfidenceSignal` Pydantic v2 model** enforcing the exact provider and numeric invariants of `engine/internal/confidence/extract.go` (`provider` restricted to `"openai" | "bedrock" | "local"`, rejecting `"anthropic"`, `NaN`/`±inf`, empty arrays, and out-of-bounds probabilities before network round-trip).
2. **`SignalFrom` (`LeluClient.signal_from`) builders** mirroring the TypeScript SDK's `LeluClient.signalFrom`:
   - `SignalFrom.openai(response)` — extracts `choices[0].logprobs.content[*].logprob` from OpenAI SDK objects or raw JSON dicts; returns `None` when `logprobs` are absent.
   - `SignalFrom.bedrock(response)` — extracts Cohere `generations[0].token_likelihoods[*].likelihood`, raw `logprobs`, or `token_probabilities`; returns `None` when no token signal is exposed (e.g., Anthropic Claude on Bedrock).
   - `SignalFrom.local(...)` — builds local model signals from `token_probabilities` (`[0.0, 1.0]`) or `entropy` + optional `entropy_max` (accepting both Pythonic kwargs and camelCase dicts).
   - `SignalFrom.anthropic(response)` — always returns `None` so callers omit the signal and let `MissingSignalMode` decide rather than fabricating token data.
3. **`AgentContext` dual-alias ergonomics** — accepts both `AgentContext(confidence_signal=sig)` (Pythonic / `#121`) and `AgentContext(signal=sig)` (TypeScript SDK parity), serializing onto top-level `"confidence_signal"` across both `authorize()` and `redeem_review()` so payload fingerprints remain identical.
4. **Local-first discovery & secret redaction** — discovers live `~/.lelu/engine.json` + `engine.key` processes without ever routing a bare `api_key` silently to cloud, and scrubs `Bearer` / `lelu_*` / `X-Lelu-Reviewer-Key` secrets from `repr()` and `AuthEngineError`.

## Wire Mapping

| Provider | Helper | Engine JSON (`confidence_signal`) | Engine Score Formula (`extract.go`) |
| :--- | :--- | :--- | :--- |
| **OpenAI** | `LeluClient.signal_from.openai(resp)` | `{"provider": "openai", "token_logprobs": [...]}` | $\frac{1}{N}\sum \text{clamp}(e^{\text{lp}_i}, 0, 1)$ |
| **Amazon Bedrock** | `LeluClient.signal_from.bedrock(resp)` | `{"provider": "bedrock", "token_logprobs": [...]}` or `{"provider": "bedrock", "token_probabilities": [...]}` | Mean clamped $\exp(\text{lp}_i)$ or mean $p_i$ |
| **Local Models** | `LeluClient.signal_from.local(entropy=..., entropy_max=...)` | `{"provider": "local", "token_probabilities": [...]}` or `{"provider": "local", "entropy": ..., "entropy_max": ...}` | Mean $p_i$ or $\text{clamp}(1 - H / H_{\max}, 0, 1)$ |
| **Anthropic** | `LeluClient.signal_from.anthropic(resp)` | `None` (omitted from body) | Handled by engine `MissingSignalMode` |

## Quick Start

```bash
pip install git+https://github.com/khoap1220-hue/lelu-sdk-py.git
```

```python
import asyncio
from lelu_sdk import AgentContext, AuthorizeRequest, LeluClient, lelu

async def main() -> None:
    # Example OpenAI chat completion response with logprobs=True
    openai_response = {
        "choices": [
            {"logprobs": {"content": [{"logprob": -0.02}, {"logprob": -0.04}]}}
        ]
    }
    sig = LeluClient.signal_from.openai(openai_response)

    async with lelu(actor="invoice_bot") as auth:
        decision = await auth.authorize(
            AuthorizeRequest(
                tool="invoice:create",
                context=AgentContext(confidence_signal=sig) if sig else None,
                args={"invoice_id": "INV-1001"},
            )
        )
        if decision.is_clean_allow:
            print(f"Authorized (confidence_used={decision.confidence_used:.2f})")
        elif decision.requires_human_review:
            outcome = await auth.wait_and_redeem(
                decision,
                tool="invoice:create",
                args={"invoice_id": "INV-1001"},
            )
            if not outcome.allowed:
                raise PermissionError(outcome.reason)
        else:
            raise PermissionError(decision.reason)

asyncio.run(main())
```

Synchronous callers can use `SyncLeluClient` with the same `AuthorizeRequest` and `SignalFrom` API.

## Development & Verification

```bash
pip install -e ".[dev]"
ruff check src tests
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -v
```

## Planned Next Phases

This repository focuses on the **strict-engine `confidence_signal` core and approval-redemption contract**:

- Forwarding `confidence_signal` builders/callbacks across framework adapters (`langchain`, `langgraph`, `crewai`, `strands`, `fastapi`).
- Cross-SDK decision conformance test vectors (`Lelu-ai/lelu#150`) and in-process YAML/CEL policy pre-evaluation (`#143`, `#146`).
- Receipt chain and Ed25519/SHA-256 audit verification CLI helpers (`#116`).

## License

[MIT](LICENSE)
