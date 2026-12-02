"""Embedding-controlled data augmentation.

Augmentations and generative transforms can produce samples that no longer match the
original data, for example a crop that removes the object or a generative model that
drifts away from its input. This module validates augmented samples in the embedding
space before they reach training:

- `GoldAugmentedDataset` wraps a dataset, applies a transform, and keeps the augmented
  sample only when its novelty (computed by a `goldener.novelty.GoldNoveltyScoringTool`
  fitted on the non-augmented samples) stays within a threshold. Otherwise, the transform
  is retried and, after the allowed trials, the non-augmented sample is returned.
"""

from logging import getLogger
from typing import Any, Callable

import torch
from torch.utils.data import Dataset

from goldener.embed import GoldEmbeddingTool
from goldener.novelty import GoldNoveltyScoringTool
from goldener.torch_utils import make_2d_tensor
from goldener.utils import validate_positive_integer

logger = getLogger(__name__)


def _identity(sample: Any) -> Any:
    return sample


class GoldAugmentedDataset(Dataset):
    """Dataset returning augmented samples only when they stay close to the original data.

    For each requested index, the wrapped dataset sample is augmented with `transform`
    and embedded with `embedder`. The embedding is scored by `scorer`, a novelty tool
    fitted on the embeddings of the non-augmented samples: the score of a sample is the
    highest novelty among its embedding vectors (higher means further from the reference).
    The first augmented sample whose score is lower than or equal to `threshold` is
    returned. When none of the `trials` attempts is acceptable, the sample processed by
    `transform_no_augmentation` is returned instead.

    If `scorer` is not fitted yet, it is fitted at construction on the embeddings of every
    sample of `dataset` processed by `transform_no_augmentation`. The `threshold` is expressed
    in the units of the scorer (cosine distance for the default
    `goldener.novelty.GoldNearestNeighborNoveltyScoringTool`).

    Samples are dictionaries; the data to embed is read at `data_key` and must be a tensor
    without batch dimension. Embeddings are computed without gradient on one sample at a time,
    flattened to vectors of shape `(num_vectors, feature_dim)` (see
    `goldener.torch_utils.make_2d_tensor`).

    Attributes:
        dataset: Wrapped dataset providing the original samples.
        embedder: Embedding tool used to describe the data of each sample.
        scorer: Novelty scoring tool used to validate augmented samples.
        transform: Augmentation applied to a dataset sample.
        transform_no_augmentation: Transformation applied to a dataset sample when no
            augmentation is accepted, and to fit the scorer. Defaults to identity.
        data_key: Key of the data to embed in a sample.
        trials: Maximum number of augmentation attempts per access.
        threshold: Highest accepted novelty score of an augmented sample.
    """

    def __init__(
        self,
        dataset: Dataset,
        embedder: GoldEmbeddingTool,
        scorer: GoldNoveltyScoringTool,
        transform: Callable[[Any], dict[str, Any]],
        transform_no_augmentation: Callable[[Any], dict[str, Any]] | None = None,
        data_key: str = "data",
        trials: int = 3,
        threshold: float = 0.5,
    ) -> None:
        """Initialize the GoldAugmentedDataset.

        Args:
            dataset: Dataset (with `__len__`) providing the original samples.
            embedder: Embedding tool whose `embed_and_fuse` accepts a batched data tensor.
            scorer: Novelty scoring tool; fitted at construction if it is not already.
            transform: Augmentation returning a sample dictionary containing `data_key`.
            transform_no_augmentation: Fallback and fitting transformation returning a
                sample dictionary. Defaults to identity.
            data_key: Key of the data tensor to embed. Defaults to "data".
            trials: Positive maximum number of augmentation attempts. Defaults to 3.
            threshold: Highest accepted novelty score. Defaults to 0.5.

        Raises:
            ValueError: If `trials` is not a positive integer, `threshold` is not finite,
                or the scorer must be fitted on an empty dataset.
        """
        validate_positive_integer(trials, "trials")
        if not torch.isfinite(torch.tensor(float(threshold))):
            raise ValueError("threshold must be finite.")

        self.dataset = dataset
        self.embedder = embedder
        self.scorer = scorer
        self.transform = transform
        self.transform_no_augmentation = transform_no_augmentation or _identity
        self.data_key = data_key
        self.trials = trials
        self.threshold = threshold

        if not self.scorer.fitted:
            self._fit_scorer()

    def __len__(self) -> int:
        """Return the number of samples of the wrapped dataset."""
        return len(self.dataset)  # type: ignore[arg-type]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Return an acceptable augmented sample, or the non-augmented one.

        Args:
            idx: Index of the sample in the wrapped dataset.

        Returns:
            The first augmented sample whose novelty score does not exceed `threshold`,
            or the sample processed by `transform_no_augmentation` after `trials` rejections.
        """
        sample = self.dataset[idx]
        for _ in range(self.trials):
            augmented = self.transform(sample)
            if self._score(augmented) <= self.threshold:
                return augmented

        return self.transform_no_augmentation(sample)

    def _embed(self, sample: dict[str, Any]) -> torch.Tensor:
        """Embed the data of one sample into vectors of shape `(num_vectors, feature_dim)`."""
        with torch.no_grad():
            embeddings = self.embedder.embed_and_fuse(
                sample[self.data_key].unsqueeze(0)
            )
        return make_2d_tensor(embeddings)

    def _score(self, sample: dict[str, Any]) -> float:
        """Return the highest novelty score among the vectors of one sample."""
        return float(self.scorer.score(self._embed(sample)).max())

    def _fit_scorer(self) -> None:
        """Fit the scorer on the non-augmented samples of the wrapped dataset."""
        n_samples = len(self)
        if n_samples == 0:
            raise ValueError("Cannot fit the scorer on an empty dataset.")

        logger.info("Fitting the novelty scorer on %d non-augmented samples", n_samples)
        reference = torch.cat(
            [
                self._embed(self.transform_no_augmentation(self.dataset[idx]))
                for idx in range(n_samples)
            ]
        )
        self.scorer.fit(reference)
