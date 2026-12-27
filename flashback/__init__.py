"""Flashback: Unbiased Horvitz-Thompson sparse softmax primitives in Triton."""

from flashback.attention import attention, retrieve
from flashback.contrastive import infonce
from flashback.cross_entropy import cross_entropy
from flashback.kl_div import kl_div

__all__ = [
    "attention",
    "cross_entropy",
    "kl_div",
    "infonce",
    "retrieve",
]
__version__ = "0.2.0"
