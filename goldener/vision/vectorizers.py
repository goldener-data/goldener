"""Vectorization tools for Vision Transformer (ViT) models.

These functions build `goldener.vectorize.GoldTensorVectorizationTool` instances keeping only some of the tokens
output by a ViT model: the class token, the prefix tokens (class and register tokens) or the patch tokens.
"""

from typing import Callable

import torch

from goldener.utils import validate_scalar

from goldener.vectorize import (
    GoldTensorVectorizationTool,
    Filter2DWithCount,
    FilterLocation,
)


def get_vit_class_token_vectorizer() -> GoldTensorVectorizationTool:
    """Get a GoldTensorVectorizationTool that keeps only the class token from a ViT model."""
    return GoldTensorVectorizationTool(
        keep=Filter2DWithCount(
            filter_count=1, keep=True, filter_location=FilterLocation.START
        ),
        channel_pos=2,
    )


def get_vit_prefix_tokens_vectorizer(
    n_prefixes: int = 5,
) -> GoldTensorVectorizationTool:
    """Get a GoldTensorVectorizationTool that keeps the first n_prefixes tokens from a ViT model.

    Args:
        n_prefixes: Positive integer number of leading tokens to keep, including
            the class token. Defaults to 5; booleans are not accepted.

    Returns:
        A vectorization tool configured for `(batch_size, num_tokens, feature_dim)`
        tensors with `channel_pos=2`, retaining the first `n_prefixes` tokens.

    Raises:
        ValueError: If `n_prefixes` is not a positive integer.
    """
    validate_scalar(
        n_prefixes,
        "n_prefixes",
        kind="integer",
        require_nonnegative=True,
        allow_zero=False,
    )

    return GoldTensorVectorizationTool(
        keep=Filter2DWithCount(
            filter_count=n_prefixes, keep=True, filter_location=FilterLocation.START
        ),
        channel_pos=2,
    )


def get_vit_patch_tokens_vectorizer(
    n_prefixes: int | None = 5,
    n_random: int | None = None,
    transform_y: Callable[[torch.Tensor], torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
) -> GoldTensorVectorizationTool:
    """Get a GoldTensorVectorizationTool that keeps the patch tokens from a ViT model.

    It optionally removes the first n_prefixes tokens and keeps n_random random tokens.

    Args:
        n_prefixes: Positive integer number of leading tokens to remove. Defaults
            to 5. If `None`, no prefixes are removed.
        n_random: Positive integer number of random tokens to keep after prefix
            removal and any target filtering.
            If None (default), no random filtering is applied.
        transform_y: An optional callable to transform the target variable y.
        generator: An optional torch.Generator for reproducibility when n_random is set.

    Returns:
        A vectorization tool configured for `(batch_size, num_tokens, feature_dim)`
        tensors with `channel_pos=2`. It removes prefixes, applies target filtering
        when relevant, then optionally samples tokens using the supplied generator.

    Raises:
        ValueError: If `n_prefixes` or `n_random` is neither a positive integer
            nor `None`. Booleans are not accepted.
    """
    validate_scalar(
        n_prefixes,
        "n_prefixes",
        kind="integer",
        require_nonnegative=True,
        allow_zero=False,
        allow_none=True,
    )
    validate_scalar(
        n_random,
        "n_random",
        kind="integer",
        require_nonnegative=True,
        allow_zero=False,
        allow_none=True,
    )

    return GoldTensorVectorizationTool(
        remove=(
            Filter2DWithCount(
                filter_count=n_prefixes,
                keep=False,
                filter_location=FilterLocation.START,
            )
            if n_prefixes is not None
            else None
        ),
        random=(
            Filter2DWithCount(
                filter_count=n_random,
                keep=True,
                filter_location=FilterLocation.RANDOM,
                generator=generator,
            )
            if n_random is not None
            else None
        ),
        channel_pos=2,
        transform_y=transform_y,
    )
