"""Clean-room Python core SDK & `confidence_signal` builders for Lelu (`Lelu-ai/lelu#121`)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

from .client import (
    DEFAULT_LOCAL_URL,
    LELU_CLOUD_URL,
    LeluClient,
    LeluInstance,
    SyncLeluClient,
    build_authorize_body,
    lelu,
)
from .local import LocalEngineInfo, discover_local_engine
from .models import (
    AgentContext,
    AuthDecision,
    AuthEngineError,
    AuthorizeRequest,
    ConfidenceProvider,
    ConfidenceSignal,
    DecisionLiteral,
    RedeemResult,
    ReviewItem,
    SimulatorTraceItem,
)
from .redact import redact_secrets
from .signals import ConfidenceFrom, SignalFrom, confidence_from, signal_from

try:
    __version__ = _dist_version("lelu-sdk-py")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = [
    "__version__",
    "AgentContext",
    "AuthDecision",
    "AuthEngineError",
    "AuthorizeRequest",
    "ConfidenceFrom",
    "ConfidenceProvider",
    "ConfidenceSignal",
    "DEFAULT_LOCAL_URL",
    "DecisionLiteral",
    "LELU_CLOUD_URL",
    "LeluClient",
    "LeluInstance",
    "LocalEngineInfo",
    "RedeemResult",
    "ReviewItem",
    "SignalFrom",
    "SimulatorTraceItem",
    "SyncLeluClient",
    "build_authorize_body",
    "confidence_from",
    "discover_local_engine",
    "lelu",
    "redact_secrets",
    "signal_from",
]
