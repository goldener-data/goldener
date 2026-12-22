"""Organize data into balanced or progressively expanding training batches.

`GoldClusterizedBatchSampler` balances batches across clusters. `GoldDensityWeightsCurriculumBatchSampler`
admits samples in ascending embedding-density order according to a pacing schedule.

- `ExhaustedClusterStrategy` controls how cluster-balanced sampling handles depleted pools.
- `PacingFunction` selects the schedule used by the curriculum sampler.
- `GoldClusterizedBatchSampler` orchestrates embedding, vectorization, clustering, and balanced batches.
- `GoldDensityWeightsCurriculumBatchSampler` orchestrates embedding, optional vectorization, density scoring, and easy-to-hard batches.
"""

from enum import Enum
from hashlib import sha256
import math
from statistics import mean
from typing import Callable
from logging import getLogger
from typing import Iterator

import torch
from torch.utils.data import Dataset, IterableDataset, Sampler, Subset
from torch import Generator
from goldener.describe import GoldDescriptor
from goldener.clusterize import GoldClusterizer
from goldener.torch_utils import (
    UniqueDataset,
    get_dataset_sample_dict,
    shuffle_list,
)
from goldener.utils import validate_scalar
from goldener.vectorize import GoldVectorizer
from goldener.weigh import GoldDensityWeigher


logger = getLogger(__name__)


class ExhaustedClusterStrategy(Enum):
    """Strategy to adopt when a cluster is exhausted within a clusterized Batch sampler.

    Inside the batch sampler with clustering, the clusters might be of different size. Thus, some clusters might be
    exhausted before the others. Here the different strategy for the batch sampler:
    -  RESTART: The exhausted cluster is reinitialized and still used for next batch sampling.
        This means that the samples of the exhausted cluster will be oversampled compared to the other clusters.
    - STOP: The batch sampler is stopped when a cluster is exhausted.
        This means that not all the samples of the other clusters will be used.
    - EXCLUDE: The exhausted cluster is excluded from the next batch sampling. This means that the samples
        of the exhausted cluster will be used only once, and that the batches will contain less
        and less clusters until all the clusters are exhausted.


    """

    RESTART = "restart"
    STOP = "stop"
    EXCLUDE = "exclude"


class GoldClusterizedBatchSampler(Sampler):
    """Batch sampler balancing samples across data clusters.

    With a random batcher, the content distribution within the batches might vary a lot.
    During the training of a model, this variation can influence badly its convergence
    leading to an underperforming model.

    In this batcher, the data is first clustered in order to gather together the samples showing a similar content.
    Samples are drawn across clusters to balance their representation in each batch.
    When there are more clusters than batch positions, a batch contains only a
    subset of the clusters.

    The randomness is still available in the process of selection among the elements of all clusters.

    Attributes:
        shuffle: if True, the order of the samples of all clusters will be shuffled before sampling,
            the batch is shuffled to change the cluster order, and once exhausted a cluster is shuffled again.
            If False, the order of the samples and clusters will be preserved.
        generator: optional generator to manage the random shuffling.
            If None, a new generator will be created with a random seed.
    """

    def __init__(
        self,
        dataset: UniqueDataset,
        batch_size: int,
        clusterizer: GoldClusterizer,
        descriptor: GoldDescriptor,
        n_clusters: int | None = None,
        vectorizer: GoldVectorizer | None = None,
        force_same_size: bool = False,
        shuffle: bool = True,
        generator: Generator | None = None,
        strategy: ExhaustedClusterStrategy = ExhaustedClusterStrategy.RESTART,
    ) -> None:
        """Initialize the batch sampler based on clustering results.

        Args:
            dataset: PyTorch dataset wrapped in `UniqueDataset` with a stable ID.
                Pass the underlying dataset to the DataLoader. For a `Subset`,
                omit `idx` from the input samples so the descriptor assigns local
                positions, including a separate position for each repeated entry.
            batch_size: batch size specifying the size of each batch. Fix the number of clusters if
                n_clusters is None.
            clusterizer: clusterizer to cluster the data into clusters.
            n_clusters: Number of clusters to create. If None, it is set to the batch size.
                It can be different from the batch size if we want to have more clusters
                than the batch size, and thus not all the clusters are present in each batch.
            descriptor: descriptor to describe the dataset before clusterization.
            vectorizer: optional vectorizer to vectorize the dataset before clusterization.
            force_same_size: if True, all the clusters are required to have the same size.
                If False, the sampler will cycle through the clusters until all the samples are exhausted. It will
                then oversample the smallest clusters.
            shuffle: if True, the order of the samples of all clusters will be shuffled before sampling,
                and once exhausted a cluster is shuffled again. If False, the order of the samples
                and clusters will be preserved.
            generator: optional generator to manage the random shuffling.
                If None, a new generator will be created with a random seed.
            strategy: strategy to apply when a cluster is exhausted. See ExhaustedClusterStrategy for more details.

        Raises:
            ValueError: If preprocessing receives an unwrapped dataset or the
                input conflicts with result table metadata, if clustering returns
                no samples, or if cluster sizes differ with `force_same_size=True`.
        """
        if not isinstance(dataset, UniqueDataset):
            raise ValueError(
                "Wrap dataset inputs in UniqueDataset with a stable identifier "
                "when using a descriptor or vectorizer."
            )
        samples = dataset.dataset
        if isinstance(samples, Subset):
            sample = get_dataset_sample_dict(
                samples,
            )
            if "idx" in sample:
                raise ValueError(
                    "The Subset dataset contains duplicate indices, which is not supported by the GoldClusterizedBatchSampler"
                    " when the dataset include the `idx` value."
                )

        self.shuffle = shuffle
        self.generator = generator

        self._batch_size = batch_size
        self._strategy = strategy

        # clusterize the dataset
        logger.info("Computing the clusters for the GoldClusterizedBatchSampler")
        description = descriptor.describe_in_table(dataset)
        vectorized = (
            description
            if vectorizer is None
            else vectorizer.vectorize_in_table(description)
        )
        if n_clusters is None:
            n_clusters = batch_size
        clusterized = clusterizer.cluster_in_table(vectorized, n_clusters)
        if clusterized.count() == 0:
            raise ValueError("No samples are present in the dataset.")

        indices_per_cluster = {
            cluster_idx: list(
                clusterizer.get_cluster_indices(
                    table=clusterized,
                    cluster_idx=cluster_idx,
                    cluster_key=clusterizer.cluster_key,
                    idx_key="idx",
                )
            )
            for cluster_idx in range(n_clusters)
        }
        self._indices_per_cluster = {
            cluster_idx: cluster_indices
            for cluster_idx, cluster_indices in indices_per_cluster.items()
            if len(cluster_indices) > 0
        }

        cluster_sizes = [len(c) for c in self._indices_per_cluster.values()]
        if force_same_size and len(set(cluster_sizes)) != 1:
            raise ValueError(
                "All the clusters are required to have the same size when `force_same_size=True`"
            )

    def get_sampling_details(
        self, n_epochs: int | None = None, n_steps: int | None = None
    ) -> dict[str, list[int]]:
        """Get the number of steps per epoch and of samples per step.

        The sampling is run from the current state of the `generator` for the requested
        number of epochs or steps. This state is restored afterwards, so the next
        iterations are not affected. The details describe the next epochs of the sampler
        as long as nothing else draws from or reseeds the `generator`. A `generator` is
        required, as a shuffled sampler draws a new random seed without one.

        Args:
            n_epochs: Number of epochs to sample. Cannot be specified with `n_steps`.
            n_steps: Number of steps (batches) to sample, the last epoch being stopped
                once this number is reached. Cannot be specified with `n_epochs`.

        Returns:
            A dictionary with the number of steps of each sampled epoch in
            `steps_per_epoch` and the number of samples of each sampled step in
            `samples_per_step`.

        Raises:
            ValueError: If `n_epochs` and `n_steps` are both specified or both None,
                if the specified one is not a positive integer, or if the sampler
                has no `generator`.
        """
        if (n_epochs is None) == (n_steps is None):
            raise ValueError("Exactly one of n_epochs and n_steps must be specified.")
        validate_scalar(
            n_epochs,
            "n_epochs",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )
        validate_scalar(
            n_steps,
            "n_steps",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )

        generator = self.generator
        if generator is None:
            raise ValueError("A generator is required to get the sampling details.")

        state = generator.get_state()

        steps_per_epoch: list[int] = []
        samples_per_step: list[int] = []
        try:
            while len(steps_per_epoch) != n_epochs and len(samples_per_step) != n_steps:
                epoch_start = len(samples_per_step)
                for batch in self:
                    samples_per_step.append(len(batch))
                    if len(samples_per_step) == n_steps:
                        break
                steps_per_epoch.append(len(samples_per_step) - epoch_start)
        finally:
            generator.set_state(state)

        return {
            "steps_per_epoch": steps_per_epoch,
            "samples_per_step": samples_per_step,
        }

    def __iter__(self) -> Iterator[list[int]]:
        generator = self.generator if self.shuffle else None
        if self.shuffle and generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)

        # order the indices of each cluster and initialize the tracking for the next index to sample for each cluster
        cluster_pools: dict[int, list[int]] = {}  # to set the ordering for each cluster
        cluster_pointers: dict[
            int, int
        ] = {}  # to select the next sample to add in the batch for each cluster
        remaining_clusters: list[
            int
        ] = []  # to track the clusters that are not exhausted yet
        exhausted_once: set[int] = set()  # to stop batching
        sampled_clusters: set[int] = set()
        for cluster_idx, cluster_indices in self._indices_per_cluster.items():
            pool = sorted(
                cluster_indices
            )  # without shuffle the samples are ordered by index
            if generator is not None:
                pool = shuffle_list(pool, generator)
            cluster_pools[cluster_idx] = pool
            cluster_pointers[cluster_idx] = 0
            remaining_clusters.append(cluster_idx)

        # define the drawing process
        def draw_samples(
            to_sample_from: list[int],
            to_sample_size: int,
        ) -> list[int]:
            """Closure drawing the next samples for the batch (one per remaining clusters).

            It defines from which cluster the samples are drawn. The samples are drawn from the pointer status of
            every cluster and this pointer is updated in place. Depending on the exhaustion strategy,
            the exhausted clusters can as well be shuffled in place.
            """
            assert to_sample_size <= len(to_sample_from)

            if to_sample_size < len(to_sample_from):
                # start by sampling in clusters not yet in the current sampled ones
                prioritized_to_sample_from = [
                    cluster_idx
                    for cluster_idx in to_sample_from
                    if cluster_idx not in sampled_clusters
                ]

                if len(prioritized_to_sample_from) > to_sample_size:
                    # remove clusters if still too many samples
                    if generator is not None:
                        prioritized_to_sample_from = shuffle_list(
                            items=prioritized_to_sample_from, generator=generator
                        )
                    prioritized_to_sample_from = prioritized_to_sample_from[
                        :to_sample_size
                    ]
                elif len(prioritized_to_sample_from) < to_sample_size:
                    # if not enough samples take from already sampled cluster
                    still_to_sample_size = to_sample_size - len(
                        prioritized_to_sample_from
                    )
                    already_sampled_to_sample_from = [
                        cluster_idx
                        for cluster_idx in to_sample_from
                        if cluster_idx in sampled_clusters
                    ]
                    if still_to_sample_size < len(already_sampled_to_sample_from):
                        if generator is not None:
                            already_sampled_to_sample_from = shuffle_list(
                                items=already_sampled_to_sample_from,
                                generator=generator,
                            )
                        already_sampled_to_sample_from = already_sampled_to_sample_from[
                            :still_to_sample_size
                        ]
                    prioritized_to_sample_from.extend(already_sampled_to_sample_from)

                to_sample_from = prioritized_to_sample_from

            sampled_clusters.update(to_sample_from)
            cluster_samples = {
                cluster_idx: cluster_pool
                for cluster_idx, cluster_pool in cluster_pools.items()
                if cluster_idx in to_sample_from
            }

            samples = []

            for cluster_idx, cluster_pool in cluster_samples.items():
                # the next item to add to the batch is the one corresponding to the pointer
                ptr = cluster_pointers[cluster_idx]
                samples.append(cluster_pool[ptr])

                # the pointer is updated depending on the exhaustion strategy
                new_pointer = ptr + 1
                if self._strategy is ExhaustedClusterStrategy.RESTART:
                    new_pointer = new_pointer % len(cluster_pool)

                    # if the pointer is exhausted, randomize again the corresponding pool
                    if new_pointer == 0:
                        exhausted_once.add(cluster_idx)
                        if generator is not None:
                            cluster_pools[cluster_idx] = shuffle_list(
                                cluster_pool, generator
                            )
                else:
                    if new_pointer >= len(cluster_pool):
                        # Stop and remove strategies are based on -1 value for exhausted clustered
                        new_pointer = -1
                        exhausted_once.add(cluster_idx)

                cluster_pointers[cluster_idx] = new_pointer

            return samples

        # draw the different batches successively
        # all the samples must be drawn at least once
        # number of batches depends on the batch size, cluster number and composition, and the exhaustion strategy
        while len(exhausted_once) < len(cluster_pools):
            if self._batch_size > len(remaining_clusters):
                # requires to select multiple times from remaining clusters
                batch: list[int] = []
                while len(batch) < self._batch_size and len(remaining_clusters) > 0:
                    still_to_get = self._batch_size - len(batch)
                    batch.extend(
                        draw_samples(
                            to_sample_from=remaining_clusters,
                            to_sample_size=min(still_to_get, len(remaining_clusters)),
                        )
                    )

                    remaining_clusters = [
                        cluster_idx
                        for cluster_idx, ptr in cluster_pointers.items()
                        if ptr != -1
                    ]
            else:
                # get all samples at once
                batch = draw_samples(
                    to_sample_from=remaining_clusters,
                    to_sample_size=self._batch_size,
                )

            if sampled_clusters.issuperset(set(remaining_clusters)):
                sampled_clusters = set()

            yield batch

            if self._strategy is ExhaustedClusterStrategy.STOP and any(
                ptr == -1 for ptr in cluster_pointers.values()
            ):
                # if the strategy is to stop at exhaustion, the batch sampling is stopped when a cluster is exhausted
                break

            remaining_clusters = [
                cluster_idx
                for cluster_idx, ptr in cluster_pointers.items()
                if ptr != -1
            ]


class PacingFunction(Enum):
    """Schedule for expanding the admitted fraction of ranked samples.

    Attributes:
        pacing_function: The schedule callable `g(t)` for normalized epoch progress.
    """

    LINEAR = "linear"
    ROOT = "root"
    STEP = "step"
    EXPONENTIAL = "exponential"

    @property
    def pacing_function(self) -> Callable[[float], float]:
        """Return the callable that evaluates this schedule at `t`.

        Returns:
            A callable accepting normalized epoch progress `t` in `[0, 1]` and
            returning the fraction of samples outside the initial prefix to
            admit, in `[0, 1]`.
        """
        if self is PacingFunction.LINEAR:
            return lambda t: t
        if self is PacingFunction.ROOT:
            return math.sqrt
        if self is PacingFunction.STEP:
            return lambda t: 0.0 if t < 1.0 else 1.0
        if self is PacingFunction.EXPONENTIAL:
            return lambda t: math.expm1(t) / math.expm1(1.0)


class GoldDensityWeightsCurriculumBatchSampler(Sampler):
    """Yield easy-to-hard batches ranked by embedding density.

    The descriptor and optional vectorizer run before the density weigher. The
    sampler ranks the scores in ascending order, with local dataset position
    breaking ties. Each epoch draws from a progressively larger prefix without
    replacement.

    Epochs are zero-based. Iteration automatically reserves the next epoch when
    its iterator first advances. Use `set_epoch` to select the next epoch.
    Checkpoints restore the next complete epoch.

    For epoch `e` and `F = full_data_epoch`, let `t = min(e / F, 1)`. The
    admitted fraction is `start_ratio + (1 - start_ratio) * g(t)`, where `g`
    is linear (`t`), root (`sqrt(t)`), step (zero until `t == 1`), or
    exponential (`expm1(t) / expm1(1)`). The callable `g` is available as
    `pacing.pacing_function`. `start_ratio` defines the initial fraction of samples
    admitted.

    The supplied weigher persists density results. Its tables must correspond to the same ordered dataset passed here.

    Attributes:
        shuffle: Whether to shuffle the admitted prefix.
        generator: Persistent CPU generator used for shuffling.
        drop_last: Whether to omit a final partial batch.
    """

    def __init__(
        self,
        dataset: UniqueDataset,
        batch_size: int,
        weigher: GoldDensityWeigher,
        descriptor: GoldDescriptor,
        vectorizer: GoldVectorizer | None = None,
        pacing: PacingFunction = PacingFunction.LINEAR,
        start_ratio: float = 0.3,
        full_data_epoch: int = 5,
        shuffle: bool = True,
        generator: Generator | None = None,
        drop_last: bool = False,
    ) -> None:
        """Initialize the sampler and compute a stable sample ranking.

        Args:
            dataset: Dataset wrapped in `UniqueDataset` with a stable ID. Items in
                a `Subset` must omit `idx` so the descriptor can assign positions
                within the subset.
            batch_size: Positive number of samples per batch.
            weigher: Weigher that scores sample density.
            descriptor: Descriptor that embeds the dataset before weighing.
            vectorizer: Optional separate vectorizer. Omit it when the descriptor
                performs vectorization.
            pacing: Schedule for expanding the admitted prefix. Defaults to linear.
            start_ratio: Initial fraction of samples admitted. Defaults to `0.3`.
            full_data_epoch: Positive epoch when all samples are admitted. Defaults to `5`.
            shuffle: Whether to shuffle the admitted samples. Defaults to `True`.
            generator: optional generator to manage the random shuffling.
                If None, a new generator will be created with a random seed.
            drop_last: Whether to omit a final partial batch. Defaults to `False`.

        Raises:
            ValueError: If the configuration or inputs are invalid, including a
                subset whose items provide `idx`.
            RuntimeError: If the density weigher finds unscored vectors or no scores.
        """
        if not isinstance(dataset, UniqueDataset):
            raise ValueError(
                "Wrap dataset inputs in UniqueDataset with a stable identifier "
                "when using a descriptor or vectorizer."
            )
        samples = dataset.dataset
        if isinstance(samples, IterableDataset):
            raise ValueError(
                "GoldDensityWeightsCurriculumBatchSampler requires a map-style dataset."
            )

        if isinstance(samples, Subset):
            sample = get_dataset_sample_dict(
                samples,
            )
            if "idx" in sample:
                raise ValueError(
                    "The Subset are not supported "
                    "by the GoldDensityWeightsCurriculumBatchSampler"
                    " when the dataset include the `idx` value."
                )

        self._set_config(
            batch_size=batch_size,
            pacing=pacing,
            start_ratio=start_ratio,
            full_data_epoch=full_data_epoch,
            shuffle=shuffle,
            generator=generator,
            drop_last=drop_last,
        )
        self._next_epoch = 0

        # compute weights from a vectorize version of the dataset
        description = descriptor.describe_in_table(dataset)
        vectorized = (
            description
            if vectorizer is None
            else vectorizer.vectorize_in_table(description)
        )
        weight_table = weigher.weigh_in_table(vectorized)

        weights = weigher.get_weights_per_idx(
            weight_table,
            weight_key=weigher.weight_key,
            idx_key="idx",
            aggregation=mean,
            normalize=False,
        )

        # sort the indices from lowest to highest weight, breaking ties by dataset position
        # small weight means high density
        self._ranked_indices = sorted(weights, key=lambda idx: (weights[idx], idx))
        ranking_digest = sha256()
        for idx in self._ranked_indices:
            ranking_digest.update(idx.to_bytes(8, "big", signed=True))
        self._ranking_fingerprint = ranking_digest.hexdigest()

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def pacing(self) -> PacingFunction:
        return self._pacing

    @property
    def start_ratio(self) -> float:
        return self._start_ratio

    @property
    def full_data_epoch(self) -> int:
        return self._full_data_epoch

    @property
    def _current_config(
        self,
    ) -> dict[str, str | int | float | bool | None | torch.Tensor]:
        return {
            "batch_size": self.batch_size,
            "pacing": self.pacing.value,
            "start_ratio": self.start_ratio,
            "full_data_epoch": self.full_data_epoch,
            "shuffle": self.shuffle,
            "generator_state": self.generator.get_state().clone()
            if self.generator is not None
            else None,
            "drop_last": self.drop_last,
        }

    def _set_config(
        self,
        batch_size: int,
        pacing: PacingFunction,
        start_ratio: float,
        full_data_epoch: int,
        shuffle: bool,
        generator: Generator | None,
        drop_last: bool,
    ) -> None:
        validate_scalar(
            batch_size,
            "batch_size",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            start_ratio,
            "start_ratio",
            kind="real",
            require_nonnegative=True,
            allow_zero=False,
        )
        if start_ratio > 1:
            raise ValueError("start_ratio must be in (0, 1].")
        validate_scalar(
            full_data_epoch,
            "full_data_epoch",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        if not isinstance(pacing, PacingFunction):
            raise ValueError("pacing must be a PacingFunction.")
        if not isinstance(shuffle, bool):
            raise ValueError("shuffle must be a boolean.")

        self.shuffle = shuffle
        self.generator = generator
        self.drop_last = drop_last

        self._batch_size = batch_size
        self._pacing = pacing
        self._start_ratio = start_ratio
        self._full_data_epoch = full_data_epoch

    def _ratio(self, epoch: int) -> float:
        # t is the normalized epoch progress, capped at 1.0 for epochs beyond full_data_epoch
        t = 1.0 if epoch >= self.full_data_epoch else epoch / self.full_data_epoch

        # compute the admitted fraction of samples for this epoch
        progress = self.pacing.pacing_function(t)

        # compute the admitted fraction of samples for this epoch
        return self.start_ratio + (1.0 - self.start_ratio) * progress

    def _num_samples(self, epoch: int) -> int:
        num_samples = len(self._ranked_indices)
        ratio = self._ratio(epoch)
        count = math.floor(num_samples * ratio)
        # Compare fractions directly because the product can round at a whole-sample boundary.
        if count < num_samples and ratio > count / num_samples:
            count += 1
        return min(num_samples, max(1, count))

    def get_info_for_epoch(self, epoch: int) -> dict[str, int | float]:
        """Return pure schedule and batch counts for a zero-based epoch.

        Args:
            epoch: Nonnegative epoch number.

        Returns:
            A dictionary with `epoch`, `batch_size`, `ratio`, `num_samples`
            (admitted count rounded up to meet the ratio), `num_yielded_samples`
            (after `drop_last`), and `num_batches`.

        Raises:
            ValueError: If `epoch` is not a nonnegative integer.
        """
        validate_scalar(epoch, "epoch", kind="integer", require_nonnegative=True)
        admitted = self._num_samples(epoch)
        yielded = admitted - admitted % self.batch_size if self.drop_last else admitted
        batches = (
            yielded // self.batch_size
            if self.drop_last
            else (yielded + self.batch_size - 1) // self.batch_size
        )
        return {
            "epoch": epoch,
            "batch_size": self.batch_size,
            "ratio": self._ratio(epoch),
            "num_samples": admitted,
            "num_yielded_samples": yielded,
            "num_batches": batches,
        }

    def set_epoch(self, epoch: int) -> None:
        """Select the next epoch without reseeding the generator.

        Args:
            epoch: Nonnegative epoch number to use for the next iterator.

        Raises:
            ValueError: If `epoch` is not a nonnegative integer.
        """
        validate_scalar(epoch, "epoch", kind="integer", require_nonnegative=True)
        self._next_epoch = epoch

    def __len__(self) -> int:
        """Return the number of batches in the next epoch without advancing state.

        Returns:
            Number of batches for `_next_epoch`.
        """
        return int(self.get_info_for_epoch(self._next_epoch)["num_batches"])

    def __iter__(self) -> Iterator[list[int]]:
        """Yield batches of positions into the original dataset.

        The iterator reserves its epoch on the first advancement and builds its
        admitted, optionally shuffled index sequence before yielding the first
        batch.

        Yields:
            Lists of dataset-local positions, with a short final list unless
            `drop_last` is enabled.
        """

        epoch = self._next_epoch
        self._next_epoch += 1

        count = self._num_samples(epoch)
        indices = self._ranked_indices[:count]

        if self.shuffle:
            if self.generator is None:
                seed = int(torch.empty((), dtype=torch.int64).random_().item())
                generator = torch.Generator()
                generator.manual_seed(seed)
            else:
                generator = self.generator
            indices = shuffle_list(indices, generator)

        stop = count - count % self.batch_size if self.drop_last else count
        for start in range(0, stop, self.batch_size):
            yield indices[start : min(start + self.batch_size, stop)]

    def state_dict(self) -> dict:
        """Return an independent epoch-boundary checkpoint.

        Returns:
            The next epoch, a fingerprint of the ordered sample indices, and the
            sampling configuration with a cloned generator state when supplied.
        """
        return {
            "next_epoch": self._next_epoch,
            "ranking_fingerprint": self._ranking_fingerprint,
            "config": self._current_config,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore saved settings and the next epoch for the same sample ranking.

        Args:
            state: Checkpoint returned by `state_dict`.

        Raises:
            ValueError: If the ranking fingerprint is missing or differs from the
                current ranking, or if the configuration, epoch, or generator state
                is invalid. The sampler remains unchanged on failure.
        """
        fingerprint = state.get("ranking_fingerprint")
        if not isinstance(fingerprint, str) or fingerprint != self._ranking_fingerprint:
            raise ValueError(
                "Curriculum sampler checkpoint must contain a matching ranking fingerprint."
            )

        next_epoch = state["next_epoch"]
        validate_scalar(
            next_epoch, "next_epoch", kind="integer", require_nonnegative=True
        )

        generator_state = state["config"]["generator_state"]
        if generator_state is not None:
            if (
                not isinstance(generator_state, torch.Tensor)
                or generator_state.dtype != torch.uint8
                or generator_state.device.type != "cpu"
            ):
                raise ValueError(
                    "Curriculum sampler generator state must be a CPU uint8 tensor."
                )
            try:
                candidate_state = generator_state.clone()
                candidate_generator = torch.Generator(device="cpu")
                candidate_generator.set_state(candidate_state)
            except (KeyError, TypeError, RuntimeError) as exc:
                raise ValueError("Invalid curriculum sampler state.") from exc
        else:
            candidate_generator = None

        self._set_config(
            batch_size=state["config"]["batch_size"],
            pacing=PacingFunction(state["config"]["pacing"]),
            start_ratio=state["config"]["start_ratio"],
            full_data_epoch=state["config"]["full_data_epoch"],
            shuffle=state["config"]["shuffle"],
            generator=candidate_generator,
            drop_last=state["config"]["drop_last"],
        )
        self._next_epoch = next_epoch
