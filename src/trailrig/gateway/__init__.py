"""OpenAI-compatible model gateway for external harnesses."""

from trailrig.gateway.backends import (
    ChatModelBackend,
    PyTriOSamplingBackend,
    ScriptedCounterBackend,
)
from trailrig.gateway.contracts import (
    ChatCompletionRequest,
    GatewayCompletion,
    GatewayExchange,
    OpenAIToolCall,
)
from trailrig.gateway.server import ModelGateway

__all__ = [
    "ChatCompletionRequest",
    "ChatModelBackend",
    "GatewayCompletion",
    "GatewayExchange",
    "ModelGateway",
    "OpenAIToolCall",
    "PyTriOSamplingBackend",
    "ScriptedCounterBackend",
]
