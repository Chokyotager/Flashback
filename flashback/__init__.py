"""Flashback: Unbiased Horvitz-Thompson sparse softmax primitives in Triton."""

from flashback.attention import attention, retrieve
from flashback.contrastive import infonce
from flashback.cross_entropy import cross_entropy
from flashback.hf import patch_model, register_transformers, unpatch_model
from flashback.kl_div import kl_div
from flashback.prefix_attention import prefix_attention

__all__ = [
    "attention",
    "prefix_attention",
    "cross_entropy",
    "kl_div",
    "infonce",
    "retrieve",
    "register_transformers",
    "patch_model",
    "unpatch_model",
]
__version__ = "0.2.2"
