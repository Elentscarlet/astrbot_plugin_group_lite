from .base import BaseTTSAdapter, TTSResult
from .generic_http import GenericHTTPTTSAdapter
from .openai_tts import OpenAITTSAdapter

__all__ = [
    "BaseTTSAdapter",
    "TTSResult",
    "OpenAITTSAdapter",
    "GenericHTTPTTSAdapter",
]
