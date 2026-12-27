"""Flashback: Unbiased Horvitz-Thompson sparse softmax primitives (Attention & Cross-Entropy)."""

from flashback.attention import attention
from flashback.cross_entropy import cross_entropy

__all__ = [
    "attention",
    "cross_entropy",
]
__version__ = "0.1.0"
