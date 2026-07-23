"""Model adapter layer: isolates every model/tokenizer-specific assumption.

Not part of the public package API (`llm_efficiency_attack/__init__.py`
exports only `Attacker`) — internal to the library.
"""

from .base import GenerationResult, ModelAdapter
from .causal import CausalAdapter
from .factory import UnsupportedModelError, build_adapter
from .seq2seq import Seq2SeqAdapter

__all__ = [
    "ModelAdapter",
    "GenerationResult",
    "Seq2SeqAdapter",
    "CausalAdapter",
    "build_adapter",
    "UnsupportedModelError",
]
