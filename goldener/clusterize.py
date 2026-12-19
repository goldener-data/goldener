"""Clustering of vectorized samples.

Clustering groups the vectorized samples in clusters, gathering similar content unless a random clustering is
used. The clusters are used to keep the variability of the data
when selecting or splitting it, and to balance the batches during training (`goldener.organize`).

- `GoldClusteringTool` is the abstract interface of the clustering algorithms.
- `GoldSKLearnClusteringTool` wraps a scikit-learn clustering estimator providing `predict` and `n_clusters`.
- `GoldRandomClusteringTool` chunks the data randomly into clusters of almost equal size.
- `MemoryScalingModel`, `MemoryEstimationResult`, and `GoldClusteringMemoryEstimator` estimate
  peak RAM/VRAM usage and recommend safe chunk sizes for `GoldClusterizer`.
- `GoldClusterizer` runs the clustering on a whole dataset of vectors, possibly in chunks, and stores the cluster
  assignments locally (one per vector by default, a sample with multiple vectors can then have multiple clusters).
  A companion view persists chunk membership for resumed clustering.
"""

import copy
import gc
import json
import math
import os
import pickle
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from logging import getLogger
from pathlib import Path
from typing import Callable, Any

import numpy as np
import pixeltable as pxt
import psutil
from pixeltable import Error, Query
from pixeltable.catalog import Table
from scipy.optimize import nnls
from typing_extensions import assert_never

import torch
from sklearn.base import ClusterMixin
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from goldener.do import GoldDoerWithTable
from goldener.pxt_utils import (
    set_value_to_idx_rows,
    GoldPxtTorchDataset,
    get_expr_from_column_name,
    get_valid_table,
    make_batch_ready_for_table,
    check_pxt_table_has_primary_key,
    get_sample_row_from_idx,
    assign_chunk,
    get_chunk_view,
)
from goldener.reduce import GoldReductionTool, GoldReductionToolWithFit
from goldener.torch_utils import get_dataset_sample_dict
from goldener.utils import (
    validate_scalar,
    validate_batched_tensor,
    filter_batch_from_indices,
)

_resource: Any = None
try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    pass


logger = getLogger(__name__)


class MemoryScalingModel(Enum):
    """Parametric memory scaling models used to extrapolate clustering memory probes.

    LINEAR: Ordinary least squares linear regression ($a_0 + a_1 n$), suited for
        algorithms whose working memory scales linearly with sample count (such as
        `KMeans`, `MiniBatchKMeans`, and `GoldRandomClusteringTool`).
    QUADRATIC: Non-negative quadratic regression via `scipy.optimize.nnls`
        ($a_0 + a_1 n + a_2 n^2$ with $a_0, a_1, a_2 \\ge 0$), suited for algorithms
        that materialize $O(n^2)$ pairwise structures (such as `AgglomerativeClustering`
        or `SpectralClustering`).
    """

    LINEAR = "linear"
    QUADRATIC = "quadratic"

    @staticmethod
    def _compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Return the coefficient of determination ($R^2$) between observed and fitted values."""
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot <= 0.0:
            return 1.0 if ss_res <= 1e-12 else 0.0
        return float(1.0 - ss_res / ss_tot)

    @staticmethod
    def _fit_linear(
        sizes: np.ndarray,
        usages: np.ndarray,
    ) -> tuple[Callable[[float], float], Callable[[float], int | None], float]:
        """Fit $a_0 + a_1 n$ via OLS and return predictor, budget solver, and $R^2$."""
        slope, intercept = np.polyfit(sizes, usages, 1)
        a0 = float(intercept)
        a1 = float(slope)
        y_pred = a0 + a1 * sizes
        r2 = MemoryScalingModel._compute_r2(usages, y_pred)

        def predict(n: float) -> float:
            return max(0.0, a0 + a1 * n)

        def solve_budget(budget_bytes: float) -> int | None:
            if budget_bytes < a0:
                return 0
            if a1 <= 1e-12:
                return None
            return int(math.floor((budget_bytes - a0) / a1 + 1e-9))

        return predict, solve_budget, r2

    @staticmethod
    def _fit_quadratic(
        sizes: np.ndarray,
        usages: np.ndarray,
    ) -> tuple[Callable[[float], float], Callable[[float], int | None], float]:
        """Fit $a_0 + a_1 n + a_2 n^2$ via NNLS and return predictor, budget solver, and $R^2$."""
        scale = float(np.max(sizes))
        u = sizes / scale
        design = np.column_stack([np.ones_like(u), u, u**2])
        coeffs, _ = nnls(design, usages)
        a0 = float(coeffs[0])
        a1 = float(coeffs[1] / scale)
        a2 = float(coeffs[2] / (scale**2))
        y_pred = a0 + a1 * sizes + a2 * (sizes**2)
        r2 = MemoryScalingModel._compute_r2(usages, y_pred)

        def predict(n: float) -> float:
            return max(0.0, a0 + a1 * n + a2 * (n**2))

        def solve_budget(budget_bytes: float) -> int | None:
            if budget_bytes < a0:
                return 0
            rem = budget_bytes - a0
            if a2 > 1e-18:
                disc = a1**2 + 4.0 * a2 * rem
                n_est = (-a1 + math.sqrt(max(0.0, disc))) / (2.0 * a2)
                return int(math.floor(n_est + 1e-9))
            if a1 > 1e-12:
                return int(math.floor(rem / a1 + 1e-9))
            return None

        return predict, solve_budget, r2

    @property
    def min_probe_points(self) -> int:
        """Minimum number of distinct probe sizes required to fit this scaling model."""
        if self is MemoryScalingModel.LINEAR:
            return 2
        elif self is MemoryScalingModel.QUADRATIC:
            return 3
        else:
            assert_never(self)

    def fit(
        self,
        probe_sizes: Sequence[int],
        measured_bytes: Sequence[int],
    ) -> tuple[Callable[[float], float], Callable[[float], int | None], float]:
        """Fit the scaling curve to probed sample sizes and measured peak memory bytes.

        Args:
            probe_sizes: Positive sample counts probed, containing at least two distinct
                sizes for `LINEAR` or at least three distinct sizes for `QUADRATIC`.
            measured_bytes: Measured peak memory delta in bytes corresponding to `probe_sizes`.

        Returns:
            A 3-tuple `(predict, solve_budget, r2_score)`:
            - `predict(n)`: Returns estimated peak memory in bytes for sample count `n`.
            - `solve_budget(budget_bytes)`: Returns the largest integer sample count whose
              predicted memory is at most `budget_bytes`, `0` if even `n = 1` exceeds the
              intercept, or `None` if the fitted curve is flat/non-increasing.
            - `r2_score`: Coefficient of determination ($R^2$) on the probe measurements.

        Raises:
            ValueError: If `probe_sizes` and `measured_bytes` have mismatched lengths,
                fewer distinct sizes than required by the model (`2` for `LINEAR`,
                `3` for `QUADRATIC`), or non-positive probe sizes.
        """
        if len(probe_sizes) != len(measured_bytes):
            raise ValueError(
                "probe_sizes and measured_bytes must have the same length."
            )
        min_points = self.min_probe_points
        if len(probe_sizes) < min_points or len(set(probe_sizes)) < min_points:
            raise ValueError(
                f"At least {min_points} distinct probe sizes are required to fit "
                f"the {self.value} scaling model."
            )
        if any(size <= 0 for size in probe_sizes):
            raise ValueError("All probe sizes must be positive integers.")

        sizes_arr = np.asarray(probe_sizes, dtype=np.float64)
        usages_arr = np.asarray(measured_bytes, dtype=np.float64)

        if self is MemoryScalingModel.LINEAR:
            return self._fit_linear(sizes_arr, usages_arr)
        elif self is MemoryScalingModel.QUADRATIC:
            return self._fit_quadratic(sizes_arr, usages_arr)
        else:
            assert_never(self)


class GoldClusteringTool(ABC):
    """Run clustering on input vectors."""

    @property
    def memory_scaling_model(self) -> MemoryScalingModel:
        """Memory scaling model assumed when extrapolating memory probes."""
        return MemoryScalingModel.LINEAR

    @property
    def default_probe_sizes(self) -> tuple[int, ...]:
        """Default laptop-safe sample sizes used when probing memory usage."""
        if self.memory_scaling_model is MemoryScalingModel.QUADRATIC:
            return (256, 512, 1024, 2048)
        return (256, 512, 1024, 2048, 4096)

    @abstractmethod
    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        """Fit the clustering tool from a given set of vectors into n clusters.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            n_clusters: Number of clusters to form.

        Returns:
            A 1D tensor with one cluster index per input row.
        """
        pass

    @abstractmethod
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Assign the input vectors to the clusters.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.

        Returns:
            A 1D tensor with one cluster index per input row.
        """
        pass


class GoldRandomClusteringTool(GoldClusteringTool):
    """Chunk data randomly into clusters of almost equal size.

    A successful `fit` labels row `i` with `i % n_clusters`, then shuffles those
    labels with this tool's NumPy `RandomState`. For `num_rows` rows, cluster
    sizes differ by at most one. When `num_rows % n_clusters` is `r` and `r` is
    not zero, cluster ids `0` through `r - 1` each receive one more row than the
    other ids. The shuffle changes which rows receive which ids and leaves those
    sizes unchanged.

    The tool always owns a `RandomState`. An integer seeds a new one. None draws
    entropy. A passed `RandomState` is used as that instance. Each successful
    `fit` of one or more rows consumes it, so a later `fit` on the same instance
    does not repeat the shuffle drawn from the original state.

    `predict` is not supported. A fit does not store centroids or another mapping
    that could label new rows.
    """

    def __init__(self, random_state: np.random.RandomState | int | None = None) -> None:
        """Build the NumPy `RandomState` consumed by later fits.

        Args:
            random_state: Seed or random state for the assignments. An integer
                seeds a new `RandomState`. None draws entropy. A `RandomState`
                is used as this tool's own random state.

        Raises:
            ValueError: If `random_state` is not a `RandomState`, an integer,
                or None.
        """
        if random_state is not None and not isinstance(
            random_state, int | np.random.RandomState
        ):
            raise ValueError(
                "The random state must be a NumPy RandomState, an integer or None, "
                f"got {type(random_state).__name__}."
            )
        if isinstance(random_state, int) or random_state is None:
            random_state = np.random.RandomState(random_state)
        self._random_state = random_state

    @property
    def random_state(self) -> dict[str, Any]:
        """Return a snapshot of this tool's random state.

        Reading this property does not advance the random state. The result is
        the state returned by `RandomState.get_state(legacy=False)`. It is not
        the seed passed to `__init__`.

        Returns:
            A snapshot of the current `RandomState`.
        """
        return self._random_state.get_state(legacy=False)

    def update_random_state(self, state: dict[str, Any]) -> None:
        """Restore this tool's random state from a previous snapshot.

        The next successful `fit` uses the restored state.

        Args:
            state: Random state, as returned by `random_state`.

        Raises:
            TypeError: If `state` is not a dictionary or a tuple.
            ValueError: If `state` is not a valid `RandomState` state.
        """
        self._random_state.set_state(state)

    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        """Randomly assign each input vector to clusters of roughly the same size.

        Labels row `i` with `i % n_clusters`, then shuffles those labels with
        this tool's NumPy `RandomState`. A one-row fit does not call `shuffle`.
        `RandomState.shuffle` draws nothing for a one-element sequence, so that
        fit draws one value with `RandomState.random()`. A successful call of
        one or more rows advances the random state.
        A call that raises does not.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            n_clusters: Number of clusters to form.

        Returns:
            A 1D tensor with one cluster index per input row.

        Raises:
            ValueError: If `x` is not a finite floating 2D tensor with positive
                feature width, or `n_clusters` exceeds the number of rows in `x`.
        """
        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        total = len(x)

        if n_clusters > total:
            raise ValueError(
                f"Number of clusters ({n_clusters}) cannot be greater than "
                f"the number of samples ({total})."
            )

        cluster_assignment = [i % n_clusters for i in range(total)]
        if len(cluster_assignment) == 1:
            self._random_state.random()
        else:
            self._random_state.shuffle(cluster_assignment)

        return torch.tensor(
            cluster_assignment,
        )

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Random clustering tool does not support predict.")


def get_random_chunk_assignment(
    to_chunk: list[int],
    max_chunk_size: int | None = None,
    random_state: int | None = None,
) -> list[list[int]]:
    """Assign indices to random chunks.

    Args:
        to_chunk: List of indices to chunk.
        max_chunk_size: Maximum size of each chunk. If None, all indices are returned
            in a single chunk.
        random_state: Optional random state for reproducibility during chunk assignment.

    Returns:
        A list of chunks, where each chunk is a list of indices
        from `to_chunk` randomly assigned and sorted.

    Raises:
        ValueError: If `to_chunk` is empty or if `max_chunk_size` is not a positive integer or None.
    """
    if not to_chunk:
        raise ValueError("to_chunk must be a non-empty list of indices.")

    validate_scalar(
        max_chunk_size,
        "max_chunk_size",
        kind="integer",
        require_nonnegative=True,
        allow_zero=False,
        allow_none=True,
    )

    to_chunk_size = len(to_chunk)
    if max_chunk_size is None or max_chunk_size >= to_chunk_size:
        return [sorted(to_chunk)]  # all in one chunk

    chunk_count = math.ceil(
        to_chunk_size / max_chunk_size
    )  # make sure chunk size is not above specification
    random_assignment = (
        GoldRandomClusteringTool(random_state=random_state)
        .fit(
            torch.zeros(to_chunk_size, 1),  # dummy input for random clustering
            chunk_count,
        )
        .tolist()
    )

    return [
        sorted(
            [
                idx_vector
                for vect_pos, idx_vector in enumerate(to_chunk)
                if random_assignment[vect_pos] == chunk_idx
            ]
        )
        for chunk_idx in range(chunk_count)
    ]


def get_chunk_assignments_from_table(
    table: Table,
    restrict_to: set[int] | None = None,
    max_chunk_size: int | None = None,
    random_state: int | None = None,
) -> list[list[int]]:
    """Get the chunk assignments from a PixelTable table.

    When all idx_vector have their chunk, they are returned as is.
    When some idx_vector have no chunk, they are randomly assigned to
    chunks of size at most max_chunk_size.

    Args:
        table: The PixelTable table to get the chunk assignments from.
        restrict_to: Optional set of idx_vector values to restrict the chunk assignments to.
        max_chunk_size: Maximum size of each chunk. If None, all indices are returned
            in a single chunk.
        random_state: Optional random state for reproducibility during chunk assignment.

    Returns:
        A list of chunks, where each chunk is a list of indices
        from the table randomly assigned.
    """
    saved_chunks: dict[int | None, list[int]] = defaultdict(list)
    query = (
        table.where(table.idx_vector.isin(restrict_to))
        if restrict_to is not None
        else table
    )

    for row in query.select(table.idx_vector, table.chunk).collect():
        saved_chunks[row["chunk"]].append(row["idx_vector"])

    if None not in saved_chunks:
        return [
            saved_chunks[key]
            for key in sorted([key for key in saved_chunks if key is not None])
        ]

    chunk_assignment = get_random_chunk_assignment(
        to_chunk=sorted(
            [
                idx_vector
                for chunk_indices in saved_chunks.values()
                for idx_vector in chunk_indices
            ]
        ),
        max_chunk_size=max_chunk_size,
        random_state=random_state,
    )
    chunk_by_vector = {
        str(idx_vector): chunk_idx
        for chunk_idx, chunk_indices in enumerate(chunk_assignment)
        for idx_vector in chunk_indices
    }
    table.update(
        {"chunk": assign_chunk(table.idx_vector, table.chunk, chunk_by_vector)}
    )

    return chunk_assignment


class GoldSKLearnClusteringTool(GoldClusteringTool):
    """Cluster data using a wrapped scikit-learn clustering estimator.

    The tool controls the randomness of stochastic estimators (such as KMeans) when
    it holds a NumPy `RandomState`: one given or seeded by `random_state`, one
    already set on the estimator, or one created by `update_random_state`. Its state
    can then be inspected with `random_state` and restored with `update_random_state`
    to replay the same random choices. Otherwise, the estimator randomness is left
    untouched. Estimators without a `random_state` parameter (such as Birch) do not
    support these controls.

    Attributes:
        tool: The wrapped scikit-learn clustering estimator.
    """

    _QUADRATIC_ESTIMATOR_NAMES: frozenset[str] = frozenset(
        {
            "AgglomerativeClustering",
            "AffinityPropagation",
            "OPTICS",
            "SpectralClustering",
        }
    )

    @property
    def memory_scaling_model(self) -> MemoryScalingModel:
        """Return `QUADRATIC` for known $O(n^2)$ sklearn estimators, otherwise `LINEAR`."""
        if any(
            cls.__name__ in self._QUADRATIC_ESTIMATOR_NAMES
            for cls in type(self.tool).__mro__
        ):
            return MemoryScalingModel.QUADRATIC
        return MemoryScalingModel.LINEAR

    def __init__(
        self,
        tool: ClusterMixin,
        random_state: np.random.RandomState | int | None = None,
    ) -> None:
        """Initialize the GoldSKLearnClusteringTool.

        Args:
            tool: A scikit-learn clustering estimator providing `predict` and `n_clusters`.
            random_state: Optional random state overriding the `random_state` of the estimator.
                An integer is used as seed of a new `RandomState`. When None, a `RandomState`
                already set on the estimator is reused; otherwise the estimator randomness is
                left untouched.

        Raises:
            ValueError: If `tool` has no `predict` method, if `random_state` is not a
                `RandomState`, an integer or None, or if `random_state` is not None
                while `tool` has no `random_state` parameter.
            NotImplementedError: If `tool` does not allow specifying `n_clusters`.
        """
        if not hasattr(tool, "predict"):
            raise ValueError(
                f"The clustering tool {tool} must provide a predict method."
            )

        if not hasattr(tool, "n_clusters"):
            raise NotImplementedError(
                f"The clustering tool {tool} must allow specifying `n_clusters`."
            )

        self.tool = tool

        if random_state is not None:
            if not isinstance(random_state, int | np.random.RandomState):
                raise ValueError(
                    "The random state must be a NumPy RandomState, an integer or None, "
                    f"got {type(random_state).__name__}."
                )
            self._check_random_state_support()

        if isinstance(random_state, int):
            random_state = np.random.RandomState(random_state)
        elif random_state is None:
            tool_random_state = getattr(tool, "random_state", None)
            if isinstance(tool_random_state, np.random.RandomState):
                random_state = tool_random_state

        self._random_state = random_state
        if random_state is not None:
            self.tool.random_state = random_state

    def _check_random_state_support(self) -> None:
        """Raise a ValueError if the wrapped estimator has no `random_state` parameter."""
        if not hasattr(self.tool, "random_state"):
            raise ValueError(
                f"The clustering tool {self.tool} has no `random_state` parameter, "
                "its random state cannot be set."
            )

    @property
    def random_state(self) -> dict[str, Any] | None:
        """Return a snapshot of the estimator random state.

        Returns:
            An independent copy of the `RandomState` state, as returned by
            `numpy.random.RandomState.get_state(legacy=False)`, or None when the
            estimator randomness is not controlled by this tool.
        """
        if self._random_state is None:
            return None
        return self._random_state.get_state(legacy=False)

    def update_random_state(self, state: dict[str, Any]) -> None:
        """Restore the estimator random state.

        When the tool has no `RandomState` yet, a new one is created and set on the
        estimator, overriding its previous `random_state`.

        Args:
            state: Random state, as returned by `random_state`.

        Raises:
            ValueError: If the estimator has no `random_state` parameter.
        """
        if self._random_state is None:
            self._check_random_state_support()
            self._random_state = np.random.RandomState()
            self.tool.random_state = self._random_state
        self._random_state.set_state(state)

    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        """Fit the scikit-learn clustering tool on the input vectors and return cluster assignments.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            n_clusters: Number of clusters to form.

        Returns:
            A 1D tensor with one cluster index per input row.

        Raises:
            ValueError: If `x` is not a finite floating 2D tensor with positive
                feature width.
        """
        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        self.tool.n_clusters = n_clusters
        x_np = x.detach().cpu().numpy()
        labels = self.tool.fit(x_np).labels_
        return torch.from_numpy(labels)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Assign the input vectors to clusters using the fitted scikit-learn clustering tool.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.

        Returns:
            A 1D tensor of cluster indices predicted for each input vector.

        Raises:
            ValueError: If `x` is not a finite floating 2D tensor with positive
                feature width.
        """
        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        x_np = x.detach().cpu().numpy()
        return torch.from_numpy(self.tool.predict(x_np))


@dataclass(frozen=True)
class MemoryEstimationResult:
    """Result of clustering memory estimation and chunk sizing.

    Attributes:
        estimated_full_ram_bytes: Estimated peak RAM delta in bytes for clustering all
            `B` vectors at once.
        estimated_full_vram_bytes: Estimated peak CUDA VRAM delta in bytes for clustering
            all `B` vectors at once, or `None` when VRAM budgeting is not active.
        recommended_chunk_size: Recommended maximum chunk size (`GoldClusterizer.chunk`)
            to fit within the provided memory budget(s), or `None` when the full input
            fits without chunking.
        recommended_n_chunks: Number of chunks required (`1` when `recommended_chunk_size`
            is `None`, otherwise `ceil(B / recommended_chunk_size)`).
        r2_score: Coefficient of determination ($R^2$) of the fitted scaling model on the
            initial probe measurements (minimum across RAM and active VRAM fits).
        is_confident: Whether `r2_score >= r2_threshold` (the Crispy confidence gate).
            When `False`, a conservative verified bracketed fallback search was used.
        probe_sizes: Sample counts actually probed during estimation, sorted ascending.
        measured_ram_bytes: Measured peak RAM delta in bytes aligned with `probe_sizes`.
        measured_vram_bytes: Measured peak CUDA VRAM delta in bytes aligned with
            `probe_sizes`, or `None` when VRAM budgeting is not active.
    """

    estimated_full_ram_bytes: int
    estimated_full_vram_bytes: int | None
    recommended_chunk_size: int | None
    recommended_n_chunks: int
    r2_score: float
    is_confident: bool
    probe_sizes: tuple[int, ...]
    measured_ram_bytes: tuple[int, ...]
    measured_vram_bytes: tuple[int, ...] | None


class GoldClusteringMemoryEstimator:
    """Estimate peak memory usage and recommend a safe chunk size for a `GoldClusteringTool`.

    The estimator probes `clustering_tool.fit` on synthetic `torch.float32` tensors of shape
    `(n, C)` for small sample counts `n`, measures peak RSS delta (and peak CUDA VRAM delta
    when `available_vram_bytes` is provided and CUDA is available), and fits the tool's
    `MemoryScalingModel`:
    - `MemoryScalingModel.LINEAR`: OLS linear regression ($a_0 + a_1 n$).
    - `MemoryScalingModel.QUADRATIC`: Non-negative quadratic regression via
      `scipy.optimize.nnls` ($a_0 + a_1 n + a_2 n^2$).

    Memory budgets (`available_ram_bytes`, `available_vram_bytes`) are always supplied
    explicitly by the caller (no automatic hardware RAM/VRAM detection or hidden safety
    margin). Input dtype is assumed to match the caller's target data (`torch.float32` for
    synthetic probes), and dimensionality reduction is outside the estimator's scope (pass
    the post-reduction `(B, C)` shape).

    A confidence gate (`r2_score >= r2_threshold`, default `0.99`) decides whether the
    parametric extrapolation is trusted directly:
    - When `r2_score >= r2_threshold`, `is_confident` is `True` and the full-size estimate
      and inverse budget solver determine `recommended_chunk_size` directly.
    - When `r2_score < r2_threshold`, `is_confident` is `False` and a conservative verified
      bracketed search runs (within `max_probe_time_s`) to find the largest verified safe
      chunk size without risking OOM.

    When `isolate_probes=True` (the default), each probe runs in a fresh Python subprocess
    for accurate peak RSS delta measurement, OOM survival, and strict per-probe deadline
    enforcement via `max_probe_time_s`. When `isolate_probes=False` (or if `clustering_tool`
    cannot be pickled), probes execute in-process while preserving the tool's `random_state`
    if supported; in-process mode checks `max_probe_time_s` before launching each probe,
    but cannot preempt an already-running C/scikit-learn `fit()` call.

    Attributes:
        clustering_tool: The `GoldClusteringTool` instance to profile.
        n_clusters: Number of clusters passed to `clustering_tool.fit`.
        input_shape: Target `(B, C)` shape (total vector count and feature dimension).
        available_ram_bytes: Explicit caller-provided RAM budget in bytes.
        available_vram_bytes: Optional explicit caller-provided CUDA VRAM budget in bytes.
        probe_sizes: Optional custom probe sample counts; defaults to
            `clustering_tool.default_probe_sizes` clamped to `[n_clusters, B]`.
        r2_threshold: Minimum $R^2$ required to trust direct scaling-model extrapolation.
        max_probe_time_s: Optional wall-clock guard in seconds across all probes. Enforced
            strictly per probe when `isolate_probes=True`; checked between probes when
            `isolate_probes=False`.
        isolate_probes: Whether to run each probe in an isolated subprocess.
    """

    _PROBE_SENTINEL: str = "__GOLDENER_PROBE_JSON__:"
    _POLL_INTERVAL_S: float = 0.01
    _FALLBACK_MAX_STEPS: int = 8
    _FALLBACK_REL_TOL: float = 0.05

    def __init__(
        self,
        clustering_tool: GoldClusteringTool,
        n_clusters: int,
        input_shape: tuple[int, int],
        available_ram_bytes: int,
        available_vram_bytes: int | None = None,
        probe_sizes: tuple[int, ...] | None = None,
        r2_threshold: float = 0.99,
        max_probe_time_s: float | None = 30.0,
        isolate_probes: bool = True,
    ) -> None:
        """Initialize the GoldClusteringMemoryEstimator.

        Args:
            clustering_tool: The `GoldClusteringTool` to estimate memory usage for.
            n_clusters: Positive number of clusters; must not exceed `input_shape[0]`.
            input_shape: Two-element `(B, C)` tuple with total vector count `B > 0`
                and feature dimension `C > 0`.
            available_ram_bytes: Explicit positive RAM budget in bytes.
            available_vram_bytes: Optional explicit positive CUDA VRAM budget in bytes.
            probe_sizes: Optional tuple of positive integer probe sizes. When `None`,
                uses `clustering_tool.default_probe_sizes` filtered to `[n_clusters, B]`.
            r2_threshold: Confidence gate threshold in `(0.0, 1.0]`. Defaults to `0.99`.
            max_probe_time_s: Optional positive wall-clock time limit in seconds across
                all probes. Defaults to `30.0`. When `isolate_probes=False`, remaining
                time is checked before launching each probe, but an in-flight C/sklearn
                `fit()` call cannot be preempted (use `isolate_probes=True` for strict
                per-probe deadline enforcement).
            isolate_probes: Whether to isolate each probe in a fresh subprocess.
                Defaults to `True`.

        Raises:
            ValueError: If `input_shape`, `n_clusters`, budgets, `probe_sizes`,
                `r2_threshold`, or `max_probe_time_s` have invalid values.
        """
        if len(input_shape) != 2 or input_shape[0] <= 0 or input_shape[1] <= 0:
            raise ValueError(
                f"input_shape must be a (B, C) tuple of positive integers, got {input_shape}."
            )
        validate_scalar(
            n_clusters,
            "n_clusters",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        if n_clusters > input_shape[0]:
            raise ValueError(
                f"n_clusters ({n_clusters}) cannot exceed input_shape[0] ({input_shape[0]})."
            )
        validate_scalar(
            available_ram_bytes,
            "available_ram_bytes",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            available_vram_bytes,
            "available_vram_bytes",
            kind="integer",
            allow_none=True,
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            r2_threshold,
            "r2_threshold",
            kind="real",
            require_nonnegative=True,
            allow_zero=False,
        )
        if r2_threshold > 1.0:
            raise ValueError(f"r2_threshold must be in (0.0, 1.0], got {r2_threshold}.")
        validate_scalar(
            max_probe_time_s,
            "max_probe_time_s",
            kind="real",
            allow_none=True,
            require_nonnegative=True,
            allow_zero=False,
        )
        if probe_sizes is not None:
            if len(probe_sizes) == 0 or any(size <= 0 for size in probe_sizes):
                raise ValueError(
                    "probe_sizes must be a non-empty tuple of positive integers."
                )

        self.clustering_tool = clustering_tool
        self.n_clusters = n_clusters
        self.input_shape = (int(input_shape[0]), int(input_shape[1]))
        self.available_ram_bytes = int(available_ram_bytes)
        self.available_vram_bytes = (
            int(available_vram_bytes) if available_vram_bytes is not None else None
        )
        self.probe_sizes = probe_sizes
        self.r2_threshold = float(r2_threshold)
        self.max_probe_time_s = (
            float(max_probe_time_s) if max_probe_time_s is not None else None
        )
        self.isolate_probes = isolate_probes

    @staticmethod
    def _get_ru_maxrss_bytes() -> int:
        """Return the current process's kernel peak RSS in bytes on Unix, or `0` on Windows."""
        if _resource is None:
            return 0
        raw = int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
        return raw if sys.platform == "darwin" else raw * 1024

    @staticmethod
    def _measure_single_probe(
        clustering_tool: GoldClusteringTool,
        n: int,
        feature_dim: int,
        n_clusters: int,
        measure_vram: bool,
    ) -> tuple[int, int | None]:
        """Run one synthetic `torch.float32` probe and return `(peak_ram_delta, peak_vram_delta)`."""
        gc.collect()
        proc = psutil.Process(os.getpid())
        baseline_rss = int(proc.memory_info().rss)
        baseline_hwm = GoldClusteringMemoryEstimator._get_ru_maxrss_bytes()

        baseline_vram = 0
        if measure_vram:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline_vram = int(torch.cuda.memory_allocated())

        polled_peak_rss = baseline_rss
        stop_event = threading.Event()

        def _poll_rss() -> None:
            nonlocal polled_peak_rss
            while not stop_event.is_set():
                try:
                    rss = int(proc.memory_info().rss)
                    if rss > polled_peak_rss:
                        polled_peak_rss = rss
                except psutil.Error:
                    break
                stop_event.wait(GoldClusteringMemoryEstimator._POLL_INTERVAL_S)

        poller = threading.Thread(target=_poll_rss, daemon=True)
        poller.start()

        try:
            gen = torch.Generator().manual_seed(0)
            x = torch.randn((n, feature_dim), dtype=torch.float32, generator=gen)
            polled_peak_rss = max(polled_peak_rss, int(proc.memory_info().rss))
            clustering_tool.fit(x, n_clusters)
            polled_peak_rss = max(polled_peak_rss, int(proc.memory_info().rss))
        finally:
            stop_event.set()
            poller.join(timeout=1.0)

        polled_peak_rss = max(polled_peak_rss, int(proc.memory_info().rss))
        polled_delta = max(0, polled_peak_rss - baseline_rss)

        final_hwm = GoldClusteringMemoryEstimator._get_ru_maxrss_bytes()
        hwm_delta = max(0, final_hwm - baseline_hwm) if final_hwm > baseline_hwm else 0
        peak_ram_delta = max(polled_delta, hwm_delta)

        peak_vram_delta: int | None = None
        if measure_vram:
            torch.cuda.synchronize()
            peak_vram_delta = max(
                0, int(torch.cuda.max_memory_allocated()) - baseline_vram
            )

        return peak_ram_delta, peak_vram_delta

    @staticmethod
    def _run_subprocess_worker() -> None:
        """Subprocess entry point: unpickle probe spec from stdin and emit JSON metrics."""
        payload = pickle.loads(sys.stdin.buffer.read())
        try:
            ram_bytes, vram_bytes = GoldClusteringMemoryEstimator._measure_single_probe(
                clustering_tool=payload["clustering_tool"],
                n=payload["n"],
                feature_dim=payload["feature_dim"],
                n_clusters=payload["n_clusters"],
                measure_vram=payload["measure_vram"],
            )
            result: dict[str, Any] = {
                "ram_bytes": ram_bytes,
                "vram_bytes": vram_bytes,
                "oom": False,
            }
        except (MemoryError, torch.cuda.OutOfMemoryError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            result = {"ram_bytes": None, "vram_bytes": None, "oom": True}
        print(
            f"{GoldClusteringMemoryEstimator._PROBE_SENTINEL}{json.dumps(result)}",
            flush=True,
        )

    def _resolve_probe_sizes(self) -> tuple[int, ...]:
        """Filter or generate sorted unique probe sizes within `[n_clusters, B]`."""
        total_vectors = self.input_shape[0]
        min_points = self.clustering_tool.memory_scaling_model.min_probe_points
        raw_sizes = (
            self.probe_sizes
            if self.probe_sizes is not None
            else self.clustering_tool.default_probe_sizes
        )
        filtered = sorted(
            {int(s) for s in raw_sizes if self.n_clusters <= s <= total_vectors}
        )
        if len(filtered) >= min_points:
            return tuple(filtered)
        available_distinct = total_vectors - self.n_clusters + 1
        if available_distinct <= min_points:
            return tuple(range(self.n_clusters, total_vectors + 1))
        target_count = min(max(len(raw_sizes), min_points, 3), 4, available_distinct)
        generated = sorted(
            {
                int(round(val))
                for val in np.geomspace(
                    self.n_clusters, total_vectors, num=target_count
                )
            }
        )
        generated = [s for s in generated if self.n_clusters <= s <= total_vectors]
        if self.n_clusters not in generated:
            generated.insert(0, self.n_clusters)
        if total_vectors not in generated:
            generated.append(total_vectors)
        return tuple(sorted(set(generated)))

    def _should_measure_vram(self) -> bool:
        """Return whether CUDA VRAM measurement is active."""
        if self.available_vram_bytes is None:
            return False
        if not torch.cuda.is_available():
            logger.warning(
                "available_vram_bytes was provided, but CUDA is not available; "
                "skipping VRAM measurement."
            )
            return False
        return True

    def _fits_budget(self, ram_bytes: int, vram_bytes: int | None) -> bool:
        """Return whether measured or predicted memory fits within all active budgets."""
        if ram_bytes > self.available_ram_bytes:
            return False
        if (
            self.available_vram_bytes is not None
            and vram_bytes is not None
            and vram_bytes > self.available_vram_bytes
        ):
            return False
        return True

    def _remaining_time_s(self, start_time: float) -> float | None:
        """Return remaining wall-clock probe time in seconds, or `None` if unbounded."""
        if self.max_probe_time_s is None:
            return None
        return max(0.0, self.max_probe_time_s - (time.perf_counter() - start_time))

    def _probe_in_process(
        self,
        n: int,
        measure_vram: bool,
    ) -> tuple[int | None, int | None, bool, bool]:
        """Run one probe in-process while preserving `clustering_tool` random state."""
        saved_state = getattr(self.clustering_tool, "random_state", None)
        update_random_state = getattr(self.clustering_tool, "update_random_state", None)
        state_snapshot = copy.deepcopy(saved_state) if saved_state is not None else None
        try:
            ram_bytes, vram_bytes = self._measure_single_probe(
                clustering_tool=self.clustering_tool,
                n=n,
                feature_dim=self.input_shape[1],
                n_clusters=self.n_clusters,
                measure_vram=measure_vram,
            )
            return ram_bytes, vram_bytes, False, False
        except (MemoryError, torch.cuda.OutOfMemoryError):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, None, True, False
        finally:
            if state_snapshot is not None and callable(update_random_state):
                update_random_state(state_snapshot)

    def _probe_subprocess(
        self,
        n: int,
        measure_vram: bool,
        timeout_s: float | None,
    ) -> tuple[int | None, int | None, bool, bool]:
        """Run one probe in an isolated Python subprocess."""
        payload = pickle.dumps(
            {
                "clustering_tool": self.clustering_tool,
                "n": n,
                "feature_dim": self.input_shape[1],
                "n_clusters": self.n_clusters,
                "measure_vram": measure_vram,
            }
        )
        env = os.environ.copy()
        package_root = str(Path(__file__).resolve().parent.parent)
        existing_pythonpath = env.get("PYTHONPATH", "")
        if package_root not in existing_pythonpath.split(os.pathsep):
            env["PYTHONPATH"] = (
                f"{package_root}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath
                else package_root
            )
        cmd = [
            sys.executable,
            "-c",
            "from goldener.clusterize import GoldClusteringMemoryEstimator; "
            "GoldClusteringMemoryEstimator._run_subprocess_worker()",
        ]
        try:
            completed = subprocess.run(
                cmd,
                input=payload,
                capture_output=True,
                timeout=timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired:
            logger.warning(
                f"Memory probe at n={n} timed out after {timeout_s:.2f}s."
                if timeout_s is not None
                else f"Memory probe at n={n} timed out."
            )
            return None, None, False, True

        if completed.returncode != 0:
            stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
            logger.warning(
                f"Isolated memory probe at n={n} exited with code {completed.returncode}"
                + (f": {stderr_text[-300:]}" if stderr_text else ".")
            )
            return None, None, True, False

        stdout_text = completed.stdout.decode("utf-8", errors="replace")
        for line in reversed(stdout_text.splitlines()):
            if line.startswith(self._PROBE_SENTINEL):
                parsed = json.loads(line[len(self._PROBE_SENTINEL) :])
                return (
                    parsed["ram_bytes"],
                    parsed["vram_bytes"],
                    bool(parsed["oom"]),
                    False,
                )

        raise RuntimeError(
            f"Isolated memory probe at n={n} produced no parseable output."
        )

    def _run_probe(
        self,
        n: int,
        measure_vram: bool,
        start_time: float,
        use_subprocess: bool,
    ) -> tuple[int | None, int | None, bool, bool]:
        """Dispatch a single probe respecting the wall-clock time guard."""
        remaining = self._remaining_time_s(start_time)
        if remaining is not None and remaining <= 0.0:
            return None, None, False, True
        if use_subprocess:
            return self._probe_subprocess(n, measure_vram, timeout_s=remaining)
        return self._probe_in_process(n, measure_vram)

    def _compute_chunks(self, max_safe_size: int | None) -> tuple[int | None, int]:
        """Convert a maximum safe chunk size into `(recommended_chunk_size, recommended_n_chunks)`.

        Raises:
            RuntimeError: If `max_safe_size` is smaller than `self.n_clusters`.
        """
        total_vectors = self.input_shape[0]
        if max_safe_size is None or max_safe_size >= total_vectors:
            return None, 1
        if max_safe_size < self.n_clusters:
            raise RuntimeError(
                "No chunk size at least n_clusters fits the provided memory budget."
            )
        chunk_size = int(max_safe_size)
        return chunk_size, math.ceil(total_vectors / chunk_size)

    def _run_fallback_search(
        self,
        measured_by_size: dict[int, tuple[int, int | None]],
        upper_unsafe_n: int | None,
        measure_vram: bool,
        start_time: float,
        use_subprocess: bool,
    ) -> int:
        """Run a conservative verified bracketed search when extrapolation is not confident.

        Raises:
            RuntimeError: If no verified chunk size at least `self.n_clusters` fits the budget.
        """
        total_vectors = self.input_shape[0]
        safe_sizes = [
            n
            for n, (ram_b, vram_b) in measured_by_size.items()
            if self._fits_budget(ram_b, vram_b)
        ]
        unsafe_sizes = [
            n
            for n, (ram_b, vram_b) in measured_by_size.items()
            if not self._fits_budget(ram_b, vram_b)
        ]
        if upper_unsafe_n is not None:
            unsafe_sizes.append(upper_unsafe_n)

        if not safe_sizes and self.n_clusters not in measured_by_size:
            remaining = self._remaining_time_s(start_time)
            if remaining is None or remaining > 0.0:
                ram_b, vram_b, oom, timed_out = self._run_probe(
                    self.n_clusters, measure_vram, start_time, use_subprocess
                )
                if not timed_out and not oom and ram_b is not None:
                    measured_by_size[self.n_clusters] = (ram_b, vram_b)
                    if self._fits_budget(ram_b, vram_b):
                        safe_sizes.append(self.n_clusters)
                    else:
                        unsafe_sizes.append(self.n_clusters)

        if not safe_sizes:
            raise RuntimeError(
                "No chunk size at least n_clusters fits the provided memory budget."
            )

        n_low = max(safe_sizes)
        n_high: int | None = min(unsafe_sizes) if unsafe_sizes else None

        if n_low >= total_vectors:
            return total_vectors

        steps_used = 0

        # Phase 1: cautiously expand by 2x until hitting the budget, B, or time guard.
        while (
            n_high is None
            and n_low < total_vectors
            and steps_used < self._FALLBACK_MAX_STEPS
        ):
            remaining = self._remaining_time_s(start_time)
            if remaining is not None and remaining <= 0.0:
                break
            nxt = min(total_vectors, n_low * 2)
            if nxt <= n_low:
                break
            steps_used += 1
            ram_b, vram_b, oom, timed_out = self._run_probe(
                nxt, measure_vram, start_time, use_subprocess
            )
            if timed_out:
                break
            if oom or ram_b is None:
                n_high = nxt
                break
            measured_by_size[nxt] = (ram_b, vram_b)
            if self._fits_budget(ram_b, vram_b):
                n_low = nxt
            else:
                n_high = nxt
                break

        # Phase 2: binary search inside [n_low, n_high] to tighten the verified safe bound.
        while (
            n_high is not None
            and steps_used < self._FALLBACK_MAX_STEPS
            and (n_high - n_low) / max(1, n_high) > self._FALLBACK_REL_TOL
        ):
            remaining = self._remaining_time_s(start_time)
            if remaining is not None and remaining <= 0.0:
                break
            mid = (n_low + n_high) // 2
            if mid <= n_low or mid >= n_high:
                break
            steps_used += 1
            ram_b, vram_b, oom, timed_out = self._run_probe(
                mid, measure_vram, start_time, use_subprocess
            )
            if timed_out:
                break
            if oom or ram_b is None:
                n_high = mid
                continue
            measured_by_size[mid] = (ram_b, vram_b)
            if self._fits_budget(ram_b, vram_b):
                n_low = mid
            else:
                n_high = mid

        return n_low

    @staticmethod
    def _collect_sorted_measurements(
        measured_by_size: dict[int, tuple[int, int | None]],
        measure_vram: bool,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...] | None]:
        """Return size-sorted `(probe_sizes, ram_bytes, vram_bytes)` tuples."""
        sorted_sizes = tuple(sorted(measured_by_size))
        ram_vals = tuple(measured_by_size[n][0] for n in sorted_sizes)
        if not measure_vram:
            return sorted_sizes, ram_vals, None
        vram_list: list[int] = []
        for n in sorted_sizes:
            vram = measured_by_size[n][1]
            vram_list.append(0 if vram is None else vram)
        return sorted_sizes, ram_vals, tuple(vram_list)

    def estimate(self) -> MemoryEstimationResult:
        """Probe `clustering_tool` and estimate memory usage and safe chunk sizing.

        Returns:
            A `MemoryEstimationResult` containing extrapolated full-dataset memory usage,
            chunk recommendation (`recommended_chunk_size=None` and `recommended_n_chunks=1`
            when the full dataset fits), $R^2$ confidence diagnostics, and probe measurements.

        Raises:
            RuntimeError: If even the smallest probe fails to complete within the memory
                or wall-clock time limits, or if no chunk size at least `n_clusters` fits
                the provided memory budget.
        """
        total_vectors = self.input_shape[0]
        measure_vram = self._should_measure_vram()
        initial_sizes = self._resolve_probe_sizes()
        start_time = time.perf_counter()

        use_subprocess = self.isolate_probes
        if use_subprocess:
            try:
                pickle.dumps(self.clustering_tool)
            except (pickle.PicklingError, AttributeError, TypeError):
                logger.warning(
                    "Clustering tool cannot be pickled for subprocess isolation; "
                    "falling back to in-process probing."
                )
                use_subprocess = False

        measured_by_size: dict[int, tuple[int, int | None]] = {}
        upper_unsafe_n: int | None = None

        for idx, probe_n in enumerate(initial_sizes):
            if idx > 0:
                remaining = self._remaining_time_s(start_time)
                if remaining is not None and remaining <= 0.0:
                    logger.warning(
                        f"Stopping memory probes after {idx} runs due to "
                        f"max_probe_time_s={self.max_probe_time_s}s."
                    )
                    break

            ram_b, vram_b, oom, timed_out = self._run_probe(
                probe_n, measure_vram, start_time, use_subprocess
            )
            if timed_out:
                break
            if oom or ram_b is None:
                upper_unsafe_n = probe_n
                break

            measured_by_size[probe_n] = (ram_b, vram_b)
            if not self._fits_budget(ram_b, vram_b):
                upper_unsafe_n = probe_n
                break

        if not measured_by_size:
            if upper_unsafe_n is not None and upper_unsafe_n <= self.n_clusters:
                raise RuntimeError(
                    "No chunk size at least n_clusters fits the provided memory budget."
                )
            raise RuntimeError(
                "Memory estimation failed: no probe completed within the provided "
                "memory and time limits."
            )

        sorted_sizes, ram_vals, vram_vals = self._collect_sorted_measurements(
            measured_by_size, measure_vram
        )
        scaling_model = self.clustering_tool.memory_scaling_model
        min_points = scaling_model.min_probe_points

        # Too few distinct probes to fit the model (e.g., small [n_clusters, B] range or early stop).
        if len(sorted_sizes) < min_points:
            verified_safe_n = self._run_fallback_search(
                measured_by_size=measured_by_size,
                upper_unsafe_n=upper_unsafe_n,
                measure_vram=measure_vram,
                start_time=start_time,
                use_subprocess=use_subprocess,
            )
            rec_chunk, rec_n_chunks = self._compute_chunks(verified_safe_n)

            final_sizes, final_ram, final_vram = self._collect_sorted_measurements(
                measured_by_size, measure_vram
            )
            est_ram, est_vram = self._estimate_full_usage(
                measured_by_size=measured_by_size,
                final_sizes=final_sizes,
                final_ram=final_ram,
                final_vram=final_vram,
                scaling_model=scaling_model,
                measure_vram=measure_vram,
            )
            return MemoryEstimationResult(
                estimated_full_ram_bytes=est_ram,
                estimated_full_vram_bytes=est_vram,
                recommended_chunk_size=rec_chunk,
                recommended_n_chunks=rec_n_chunks,
                r2_score=0.0,
                is_confident=False,
                probe_sizes=final_sizes,
                measured_ram_bytes=final_ram,
                measured_vram_bytes=final_vram,
            )

        ram_predict, ram_solve, ram_r2 = scaling_model.fit(sorted_sizes, ram_vals)
        est_full_ram = (
            measured_by_size[total_vectors][0]
            if total_vectors in measured_by_size
            else max(0, int(round(ram_predict(total_vectors))))
        )

        vram_solve: Callable[[float], int | None] | None = None
        est_full_vram: int | None = None
        r2_score = ram_r2

        if vram_vals is not None:
            vram_predict, vram_solve, vram_r2 = scaling_model.fit(
                sorted_sizes, vram_vals
            )
            est_full_vram = (
                measured_by_size[total_vectors][1]
                if total_vectors in measured_by_size
                else max(0, int(round(vram_predict(total_vectors))))
            )
            r2_score = min(ram_r2, vram_r2)

        is_confident = r2_score >= self.r2_threshold

        if is_confident:
            if upper_unsafe_n is None and self._fits_budget(
                est_full_ram, est_full_vram
            ):
                rec_chunk, rec_n_chunks = None, 1
            else:
                ram_limit_n = ram_solve(self.available_ram_bytes)
                vram_limit_n = (
                    vram_solve(self.available_vram_bytes)
                    if vram_solve is not None and self.available_vram_bytes is not None
                    else None
                )
                bounds = [
                    n
                    for n in (total_vectors, ram_limit_n, vram_limit_n)
                    if n is not None
                ]
                if upper_unsafe_n is not None:
                    bounds.append(upper_unsafe_n - 1)
                rec_chunk, rec_n_chunks = self._compute_chunks(min(bounds))
            return MemoryEstimationResult(
                estimated_full_ram_bytes=est_full_ram,
                estimated_full_vram_bytes=est_full_vram,
                recommended_chunk_size=rec_chunk,
                recommended_n_chunks=rec_n_chunks,
                r2_score=r2_score,
                is_confident=True,
                probe_sizes=sorted_sizes,
                measured_ram_bytes=ram_vals,
                measured_vram_bytes=vram_vals,
            )

        logger.info(
            f"Memory scaling fit R^2={r2_score:.4f} is below r2_threshold={self.r2_threshold:.4f}; "
            "running conservative verified fallback search."
        )
        verified_safe_n = self._run_fallback_search(
            measured_by_size=measured_by_size,
            upper_unsafe_n=upper_unsafe_n,
            measure_vram=measure_vram,
            start_time=start_time,
            use_subprocess=use_subprocess,
        )
        rec_chunk, rec_n_chunks = self._compute_chunks(verified_safe_n)

        final_sizes, final_ram, final_vram = self._collect_sorted_measurements(
            measured_by_size, measure_vram
        )
        est_full_ram, est_full_vram = self._estimate_full_usage(
            measured_by_size=measured_by_size,
            final_sizes=final_sizes,
            final_ram=final_ram,
            final_vram=final_vram,
            scaling_model=scaling_model,
            measure_vram=measure_vram,
        )

        return MemoryEstimationResult(
            estimated_full_ram_bytes=est_full_ram,
            estimated_full_vram_bytes=est_full_vram,
            recommended_chunk_size=rec_chunk,
            recommended_n_chunks=rec_n_chunks,
            r2_score=r2_score,
            is_confident=False,
            probe_sizes=final_sizes,
            measured_ram_bytes=final_ram,
            measured_vram_bytes=final_vram,
        )

    def _estimate_full_usage(
        self,
        measured_by_size: dict[int, tuple[int, int | None]],
        final_sizes: tuple[int, ...],
        final_ram: tuple[int, ...],
        final_vram: tuple[int, ...] | None,
        scaling_model: MemoryScalingModel,
        measure_vram: bool,
    ) -> tuple[int, int | None]:
        """Estimate full `(B, C)` RAM and optional VRAM usage from collected probes."""
        total_vectors = self.input_shape[0]
        if total_vectors in measured_by_size:
            return (
                measured_by_size[total_vectors][0],
                measured_by_size[total_vectors][1] if measure_vram else None,
            )

        fit_model: MemoryScalingModel | None = None
        if len(final_sizes) >= scaling_model.min_probe_points:
            fit_model = scaling_model
        elif len(final_sizes) >= MemoryScalingModel.LINEAR.min_probe_points:
            fit_model = MemoryScalingModel.LINEAR

        if fit_model is not None:
            ram_pred, _, _ = fit_model.fit(final_sizes, final_ram)
            est_ram = max(0, int(round(ram_pred(total_vectors))))
            est_vram: int | None = None
            if final_vram is not None:
                vram_pred, _, _ = fit_model.fit(final_sizes, final_vram)
                est_vram = max(0, int(round(vram_pred(total_vectors))))
            return est_ram, est_vram

        only_n = final_sizes[0]
        est_ram = int(round(final_ram[0] * total_vectors / only_n))
        est_vram = (
            int(round(final_vram[0] * total_vectors / only_n))
            if final_vram is not None
            else None
        )
        return est_ram, est_vram


class GoldClusterizer(GoldDoerWithTable):
    """Cluster data points from vectorized samples.

    The GoldClusterizer processes a dataset or PixelTable table to perform clustering using a
    clustering algorithm on already vectorized representations. The clustering results are stored
    in a local PixelTable table (specified by `table_path`) so that the clustering process is idempotent:
    calling the same operation multiple times will not duplicate or recompute clustering that are already
    present in the table.

    If the dataset is too big to fit into memory or the clustering algorithm is too
    computationally expensive, the clustering can be performed in chunks. Chunk membership
    is stored in a view at `<table_path>_chunks`, which adds a nullable integer `chunk`
    column to the intermediate table. Complete assignments for pending vectors are reused
    on resume; incomplete assignments are redrawn in full for the pending population.
    The column name `chunk` is reserved for this view and cannot be used by configurable
    column keys or `to_keep_schema`.
    All torch tensors will be converted to numpy arrays before saving.

    The clustering can operate in a sequential (single-process) mode or a
    distributed mode (not implemented). The table schema is created/validated automatically and will include
    minimal indexing columns (`idx`, `idx_vector`) required to link clustered samples back to
    their originating data points.

    Attributes:
        table_path: Path to the PixelTable table where clustering results will be stored locally.
        clustering_tool: The GoldClusteringTool implementing the clustering algorithm.
        reducer: Optional GoldReductionTool instance for dimensionality reduction before clustering.
        chunk: Optional chunk size for processing data in chunks to reduce memory consumption.
        collate_fn: Optional function to collate dataset samples into batches composed of
            dictionaries with at least the key specified by `vectorized_key` returning a PyTorch Tensor.
            If None, `collate_keeping_sequences_as_sequences` is used, which preserves sequence-valued
            fields as one sequence per sample.
        vectorized_key: Key in the batch dictionary that contains the vectorized data for the clustering. Default is "vectorized".
        include_vectorized_in_table: Whether to keep the vectorized data in the cluster table.
            It is only applied if the cluster table is created from a Table (it is forced anyway for Dataset). Default is False.
        cluster_key: Column name to store the clustering value in the PixelTable table. Default is "cluster".
        label_key: Optional key for label-based stratified clustering.
        to_keep_schema: Optional dictionary defining additional columns to keep from the original dataset/table
            into the cluster table. The keys are the column names and the values are the PixelTable types.
        min_pxt_insert_size: Minimum number of rows to accumulate before inserting into PixelTable. Default is 100.
        batch_size: Batch size used when iterating over the data.
        num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
        allow_existing: If False, an error will be raised when the table already exists. Default is True.
        distribute: Whether to use distributed processing for clustering and table population. Not implemented yet. Default is False.
        drop_table: Whether to drop the cluster table after creating the dataset with clustering results. It is only applied
            when using `cluster_in_dataset`. Default is False.
        max_batches: Optional maximum number of batches to process. Useful for testing on a small subset of the dataset.
        random_state: Optional random state for reproducibility during chunk assignment.
        force_same_cluster: If True, all vectors from the same sample (same `idx`) are assigned
            to the same cluster. The assignment to a cluster depends on the last clusterized vector
            of the sample (suboptimal but easiest solution). Default is False.
    """

    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }
    _RESERVED_KEYS: frozenset[str] = frozenset({"idx", "idx_vector", "chunk"})

    def __init__(
        self,
        table_path: str,
        clustering_tool: GoldClusteringTool,
        reducer: GoldReductionTool | None = None,
        chunk: int | None = None,
        collate_fn: Callable | None = None,
        vectorized_key: str = "vectorized",
        include_vectorized_in_table: bool = False,
        cluster_key: str = "cluster",
        label_key: str | None = None,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        drop_table: bool = False,
        max_batches: int | None = None,
        random_state: int | None = None,
        force_same_cluster: bool = False,
    ) -> None:
        """Initialize the GoldClusterizer with configuration parameters.

        Args:
            table_path: Path to the PixelTable table where clustering results will be stored locally.
            clustering_tool: The GoldClusteringTool implementing the clustering algorithm.
            reducer: Optional GoldReductionTool instance for dimensionality reduction before clustering.
            chunk: Optional chunk size for processing data in chunks to reduce memory consumption.
            collate_fn: Optional function to collate dataset samples into batches composed of
                dictionaries with at least the key specified by `vectorized_key` returning a PyTorch Tensor.
                If None, `collate_keeping_sequences_as_sequences` is used, which preserves sequence-valued
                fields as one sequence per sample.
            vectorized_key: Key in the batch dictionary that contains the vectorized data for the clustering. Default is "vectorized".
            include_vectorized_in_table: Whether to keep the vectorized data in the cluster table. Defaults to False.
                    It is only applied if the cluster table is created from a Table (it is forced anyway for Dataset).
            cluster_key: Column name to store the clustering value in the PixelTable table. Default is "cluster".
            label_key: Optional key for label-based stratified clustering.
            to_keep_schema: Optional dictionary defining additional columns to keep from the original dataset/table
                into the cluster table. The keys are the column names and the values are the PixelTable types.
            min_pxt_insert_size: Minimum number of rows to accumulate before inserting into PixelTable. Default is 100.
            batch_size: Batch size used when iterating over the data.
            num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
            allow_existing: If False, an error will be raised when the table already exists. Default is True.
            distribute: Whether to use distributed processing for clustering and table population. Not implemented yet. Default is False.
            drop_table: Whether to drop the cluster table after creating the dataset with clustering results. It is only applied
                when using `cluster_in_dataset`. Default is False.
            max_batches: Optional maximum number of batches to process. Useful for testing on a small subset of the dataset.
            random_state: Optional random state for reproducibility during chunk assignment.
            force_same_cluster: If True, all vectors from the same sample (same `idx`) are assigned
                to the same cluster. The assignment to a cluster depends on the last clusterized vector
                of the sample (suboptimal but easiest solution). Default is False.

        Raises:
            ValueError: If `chunk` is not a positive integer or None, or a configurable
                column key or `to_keep_schema` uses the reserved name `chunk`.
            NotImplementedError: If `distribute` is True.
            ValueError: If a customizable key uses `idx` or `idx_vector`, collides
                with an identity column, or shares its value with another key, or
                if `to_keep_schema` uses one of those columns (see `GoldDoerWithTable`).
        """
        self.clustering_tool = clustering_tool
        self.reducer = reducer
        validate_scalar(
            chunk,
            "chunk",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )
        self.chunk = chunk
        self.vectorized_key = vectorized_key
        self.include_vectorized_in_table = include_vectorized_in_table
        self.cluster_key = cluster_key
        if distribute:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldClusterizer."
            )
        self._distribute = distribute
        self.random_state = random_state
        self.force_same_cluster = force_same_cluster
        super().__init__(
            allow_existing=allow_existing,
            drop_table=drop_table,
            max_batches=max_batches,
            collate_fn=collate_fn,
            to_keep_schema=to_keep_schema,
            min_pxt_insert_size=min_pxt_insert_size,
            batch_size=batch_size,
            num_workers=num_workers,
            table_path=table_path,
            label_key=label_key,
        )

    @property
    def distribute(self) -> bool:
        """Whether distributed processing is enabled."""
        return self._distribute

    @distribute.setter
    def distribute(self, value: bool) -> None:
        """Set whether distributed processing is enabled.

        Raises:
            NotImplementedError: If `value` is True.
        """
        if value:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldClusterizer."
            )
        self._distribute = value

    def cluster_in_dataset(
        self,
        cluster_from: Dataset | Table,
        n_clusters: int,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> GoldPxtTorchDataset:
        """Cluster the data and return results as a GoldPxtTorchDataset.

        The clustering process applies a clustering algorithm on already vectorized
        representations of the data points and stores results in a PixelTable table specified by `table_path`.
        When the chunk attribute is set, the clustering is performed in chunks to reduce memory consumption.
        If a reducer is provided, the vectors are reduced in dimension before applying the clustering.

        This is a convenience wrapper that runs `cluster_in_table` to populate
        (or resume populating) the PixelTable table, then wraps the table into a
        `GoldPxtTorchDataset` for downstream consumption. If `drop_table` is True,
        the table will be removed after the dataset is created.

        Args:
            cluster_from: Dataset or Table to cluster. If a Dataset is provided, each item should be a
                dictionary with at least the `vectorized_key`, `idx_vector` and `idx` keys after applying the collate_fn.
                If a Table is provided, it should contain at least the `vectorized_key` and `idx` columns.
            n_clusters: Number of clusters to create.
            restrict_to: Optional set of indices to restrict the clustering to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.
        Returns:
            A GoldPxtTorchDataset containing at least the clustering information in the `cluster_key` key
                and `idx` (index of the sample) and `idx_vector` (index of the vector) keys as well.
        """

        cluster_table = self.cluster_in_table(
            cluster_from,
            n_clusters,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )

        cluster_dataset = GoldPxtTorchDataset(cluster_table, keep_cache=True)

        if self.drop_table:
            pxt.drop_table(f"{self.table_path}_chunks", if_not_exists="ignore")
            pxt.drop_table(cluster_table)

        return cluster_dataset

    def cluster_in_table(
        self,
        cluster_from: Dataset | Table,
        n_clusters: int,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Table:
        """Cluster the data and store results in a PixelTable table.

        The clustering process applies a clustering algorithm on already vectorized
        representations of the data points and stores results in a PixelTable table specified by `table_path`.
        When the chunk attribute is set, the clustering is performed in chunks to reduce memory consumption.
        If a reducer is provided, the vectors are reduced in dimension before applying the clustering.

        This method is idempotent (i.e., failure proof), meaning that if it is called
        multiple times on the same dataset or table, it will restart the clustering process
        based on the vectors already present in the PixelTable table.

        Args:
            cluster_from: Dataset or Table to select from. If a Dataset is provided, each item should be a
                dictionary with at least the `vectorized_key` and `idx` keys after applying the collate_fn.
                If a Table is provided, it should contain at least the `vectorized_key`, `idx` and `idx_vector` columns.
            n_clusters: Number of clusters to create.
            restrict_to: Optional set of indices to restrict the clustering to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            A PixelTable Table containing at least the clustering information in the `cluster_key` column
                and `idx` (index of the sample) and `idx_vector` (index of the vector) columns as well.

        Raises:
            ValueError: If `restriction_idx_key` is not `"idx"` or `"idx_vector"`,
                or if n_clusters is less than or equal to 1.
        """
        if restriction_idx_key not in ("idx", "idx_vector"):
            raise ValueError(
                "restriction_idx_key must be either 'idx' or 'idx_vector'."
            )

        if n_clusters <= 1:
            raise ValueError(
                "cluster_in_table requires n_clusters to be greater than 1."
            )

        logger.info(f"Loading the existing clustering table from {self.table_path}")
        try:
            old_cluster_table = pxt.get_table(
                self.table_path,
                if_not_exists="ignore",
            )
        except Error:
            logger.info(f"No existing clustering table from {self.table_path}")
            old_cluster_table = None

        # clustering table is expected to have a primary key allowing to idempotent updates
        if old_cluster_table is not None:
            check_pxt_table_has_primary_key(old_cluster_table, {"idx_vector"})

        if not self.allow_existing and old_cluster_table is not None:
            raise ValueError(
                f"Table at path {self.table_path} already exists and "
                "allow_existing is set to False."
            )

        if isinstance(cluster_from, Table):
            cluster_table = self._cluster_table_from_table(
                cluster_from=cluster_from,
                old_cluster_table=old_cluster_table,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
        else:
            cluster_table = self._cluster_table_from_dataset(
                cluster_from,
                old_cluster_table,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
            cluster_from = cluster_table

        assert isinstance(cluster_from, Table)

        still_to_cluster_count = self.get_cluster_count(
            cluster_table,
            self.cluster_key,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )
        if still_to_cluster_count == 0:
            logger.info(f"Cluster table {self.table_path} already fully clustered")
            return cluster_table
        elif self.distribute:
            self._distributed_cluster(
                cluster_from,
                cluster_table,
                n_clusters,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
        else:
            self._sequential_cluster(
                cluster_from,
                cluster_table,
                n_clusters,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )

        logger.info(
            f"Cluster table {self.table_path} successfully clustered in {n_clusters} clusters."
        )

        return cluster_table

    def _cluster_table_from_table(
        self,
        cluster_from: Table,
        old_cluster_table: Table | None,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Table:
        """Create or validate the cluster table schema from a PixelTable table.

        This private method sets up the table structure with necessary columns for tracking
        clustering status and ensures all rows from the source table are represented.

        Args:
            cluster_from: The source PixelTable table to cluster.
            old_cluster_table: Existing cluster table if resuming, or None.
            restrict_to: Optional set of indices to add to the cluster table.
            restriction_idx_key: Column name used to restrict source rows.

        Returns:
            The cluster table with proper schema and initial rows.

        Raises:
            ValueError: If the source table does not contain the required `vectorized_key` column,
                or if the source table is empty when trying to infer the vectorized data schema.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()

        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        if self.label_key is not None:
            minimal_schema[self.label_key] = pxt.String

        cluster_table = get_valid_table(
            table=old_cluster_table
            if old_cluster_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )

        if self.vectorized_key not in cluster_from.columns():
            raise ValueError(
                f"Table at path {self.table_path} does not contain "
                f"the required column {self.vectorized_key}."
            )

        cluster_table_cols = cluster_table.columns()
        if self.cluster_key not in cluster_table_cols:
            cluster_table.add_column(if_exists="error", **{self.cluster_key: pxt.Int})

        if (
            self.include_vectorized_in_table
            and self.vectorized_key not in cluster_table_cols
        ):
            idx_vectors = [
                row["idx_vector"] for row in cluster_from.sample(1).collect()
            ]
            if not idx_vectors:
                raise ValueError(
                    f"Source table at {self.table_path} is empty, cannot sample vectorized data for schema inference."
                )
            sample = get_sample_row_from_idx(
                cluster_from,
                idx_key="idx_vector",
                # make sure to take an existing vector
                idx=idx_vectors[0],
                collate_fn=self.collate_fn,
                expected_keys=[self.vectorized_key],
            )

            vectorized_value = sample[self.vectorized_key].squeeze(0)
            cluster_table.add_column(
                **{
                    self.vectorized_key: pxt.Array[  # type: ignore[misc]
                        vectorized_value.shape, pxt.Float
                    ]
                }
            )

        if cluster_table.count() > 0:
            to_cluster_indices = set(
                [
                    row["idx_vector"]
                    for row in cluster_from.select(cluster_from.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            already_in_cluster_table = set(
                [
                    row["idx_vector"]
                    for row in cluster_table.select(cluster_table.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            still_to_cluster = to_cluster_indices.difference(already_in_cluster_table)
            if not still_to_cluster:
                logger.info(
                    f"The cluster table is already initialized in {self.table_path}"
                )
                return cluster_table

        col_list = ["idx", self.vectorized_key]
        if self.to_keep_schema is not None:
            col_list.extend(list(self.to_keep_schema.keys()))

        if self.cluster_key in cluster_from.columns():
            col_list.append(self.cluster_key)

        if self.label_key is not None and self.label_key in cluster_from.columns():
            col_list.append(self.label_key)

        self._add_rows_to_cluster_table_from_dataset(
            cluster_from=GoldPxtTorchDataset(
                cluster_from.select(
                    *[
                        get_expr_from_column_name(cluster_from, col)
                        for col in col_list + ["idx_vector"]
                    ]
                ),
                keep_cache=False,
            ),
            cluster_table=cluster_table,
            include_vectorized=self.include_vectorized_in_table,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )

        return cluster_table

    def _cluster_table_from_dataset(
        self,
        cluster_from: Dataset,
        old_cluster_table: Table | None,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Table:
        """Create or validate the cluster table schema from a PyTorch Dataset.

        This private method sets up the table structure with necessary columns
        and validate that the vectorized column is present in the dataset.

        Args:
            cluster_from: The source PyTorch Dataset to select from.
            old_cluster_table: Existing clustering table if resuming, or None.
            restrict_to: Optional set of indices to add to the cluster table.
            restriction_idx_key: Key used to restrict source samples.

        Returns:
            The clustering table with proper schema.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()
        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        if self.label_key is not None:
            minimal_schema[self.label_key] = pxt.String

        cluster_table = get_valid_table(
            table=old_cluster_table
            if old_cluster_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )
        cluster_table_cols = cluster_table.columns()
        if self.vectorized_key not in cluster_table_cols:
            sample = get_dataset_sample_dict(
                cluster_from,
                collate_fn=self.collate_fn,
                expected=[self.vectorized_key],
            )

            vectorized_value = (
                sample[self.vectorized_key].squeeze(0).detach().cpu().numpy()
            )
            cluster_table.add_column(
                **{
                    self.vectorized_key: pxt.Array[  # type: ignore[misc]
                        vectorized_value.shape, pxt.Float
                    ]
                }
            )

        if self.cluster_key not in cluster_table_cols:
            cluster_table.add_column(if_exists="error", **{self.cluster_key: pxt.Int})

        self._add_rows_to_cluster_table_from_dataset(
            cluster_from,
            cluster_table,
            include_vectorized=True,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )

        return cluster_table

    def _add_rows_to_cluster_table_from_dataset(
        self,
        cluster_from: Dataset,
        cluster_table: Table,
        include_vectorized: bool = False,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Add rows from the source dataset to the cluster table.

        This private method iterates through the dataset in batches and populates the
        cluster table with vectorized data and metadata, skipping already processed samples.

        Args:
            cluster_from: The source PyTorch Dataset.
            cluster_table: The clustering table to populate.
            include_vectorized: Whether to include the vectorized data in the cluster table.
            restrict_to: Optional set of indices to add to the cluster table.
            restriction_idx_key: Key used to restrict source samples.
        """
        dataloader = DataLoader(
            cluster_from,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        already_in_clustering = set(
            [
                row["idx_vector"]
                for row in cluster_table.select(cluster_table.idx_vector).collect()
            ]
        )
        not_empty = (
            len(already_in_clustering) > 0
        )  # allow to filter out already described samples

        ready_to_insert: list[dict[str, Any]] = []

        for batch_idx, batch in tqdm(
            enumerate(dataloader),
            desc="Initializing rows for the clustering table",
            total=(
                None if hasattr(cluster_from, "__len__") is False else len(dataloader)
            ),
        ):
            # Stop if we've processed enough batches
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break

            if "idx_vector" not in batch:
                starts = batch_idx * self.batch_size
                batch["idx_vector"] = [
                    starts + idx for idx in range(len(batch[self.vectorized_key]))
                ]

            if "idx" not in batch:
                batch["idx"] = batch["idx_vector"]

            if restrict_to is not None:
                to_remove = {
                    int(idx.item()) if isinstance(idx, torch.Tensor) else int(idx)
                    for idx in batch[restriction_idx_key]
                } - restrict_to
                if to_remove:
                    batch = filter_batch_from_indices(
                        batch,
                        to_remove,
                        index_key=restriction_idx_key,
                    )
                    if len(batch) == 0:
                        continue

            # Keep only not yet included samples in the batch
            if not_empty:
                batch = filter_batch_from_indices(
                    batch,
                    already_in_clustering,
                    index_key="idx_vector",
                )

                if len(batch) == 0:
                    continue  # all samples already described

            if self.cluster_key not in batch:
                batch[self.cluster_key] = [
                    None for _ in range(len(batch[self.vectorized_key]))
                ]

            already_in_clustering.update(
                [
                    idx.item() if isinstance(idx, torch.Tensor) else idx
                    for idx in batch["idx_vector"]
                ]
            )
            to_insert_keys = ["idx", self.cluster_key]
            if self.to_keep_schema is not None:
                to_insert_keys.extend(list(self.to_keep_schema.keys()))
            if self.label_key is not None and self.label_key in batch:
                to_insert_keys.append(self.label_key)
            if include_vectorized:
                to_insert_keys.append(self.vectorized_key)

            batch_as_list = make_batch_ready_for_table(
                batch,
                to_insert_keys,
                "idx_vector",
            )

            ready_to_insert.extend(batch_as_list)
            if len(ready_to_insert) >= self.min_pxt_insert_size:
                cluster_table.insert(ready_to_insert)
                ready_to_insert = []

        if ready_to_insert:
            cluster_table.insert(ready_to_insert)

    @staticmethod
    def get_cluster_pxt_query(
        table: Table,
        cluster_key: str,
        cluster_idx: int | None = None,
        label_key: str | None = None,
        label_value: str | None = None,
        idx_key: str = "idx_vector",
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Query:
        """Get the Pixeltable query to access samples clustered in a given cluster.

        Args:
            table: PixelTable table to query.
            cluster_key: Column name used to store the clustering values.
            cluster_idx: Value in the cluster column to filter samples.
            label_key: Optional column name used to filter samples by label.
            label_value: Optional label value to filter samples by label.
            idx_key: Column name used to get sample indices.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns: A Pixeltable Query object that can be used to access
            the samples in the specified cluster (and label if specified).

        Raises:
            ValueError: If only one of `label_key` or `label_value` is provided (both must be set together).
        """
        cluster_col = get_expr_from_column_name(table, cluster_key)
        idx_col = get_expr_from_column_name(table, idx_key)

        if label_value is not None and label_key is not None:
            label_col = get_expr_from_column_name(table, label_key)
            query = (cluster_col == cluster_idx) & (label_col == label_value)
        else:
            if label_key is not None or label_value is not None:
                raise ValueError("label_key and label_value must be set together.")
            query = cluster_col == cluster_idx  # noqa: E712

        if restrict_to is not None:
            restrict_idx_col = get_expr_from_column_name(table, restriction_idx_key)
            query = query & restrict_idx_col.isin(restrict_to)

        return table.where(query).select(idx_col).distinct()

    @staticmethod
    def get_cluster_indices(
        table: Table,
        cluster_key: str = "cluster",
        cluster_idx: int | None = None,
        label_key: str | None = None,
        label_value: str | None = None,
        idx_key: str = "idx_vector",
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> set[int]:
        """Get the indices of samples clustered in a given cluster.

        Args:
            table: PixelTable table to query.
            cluster_key: Column name used to store the clustering values.
            cluster_idx: Value in the cluster column to filter samples.
            label_key: Optional column name used to filter samples by label.
            label_value: Optional label value to filter samples by label.
            idx_key: Column name used to get sample indices.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns: A set of indices corresponding to the samples in the specified cluster (and label if specified).

        Raises:
            ValueError: If only one of `label_key` or `label_value` is provided (both must be set together).
        """
        return set(
            [
                row[idx_key]
                for row in GoldClusterizer.get_cluster_pxt_query(
                    table=table,
                    cluster_key=cluster_key,
                    cluster_idx=cluster_idx,
                    label_key=label_key,
                    label_value=label_value,
                    idx_key=idx_key,
                    restrict_to=restrict_to,
                    restriction_idx_key=restriction_idx_key,
                ).collect()
            ]
        )

    @staticmethod
    def get_cluster_count(
        table: Table,
        cluster_key: str,
        cluster_idx: int | None = None,
        label_key: str | None = None,
        label_value: str | None = None,
        idx_key: str = "idx_vector",
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> int:
        """Get the number of samples clustered in a given cluster.

        Args:
            table: PixelTable table to query.
            cluster_key: Column name used to store the clustering values.
            cluster_idx: Value in the cluster column to filter samples.
            label_key: Optional column name used to filter samples by label.
            label_value: Optional label value to filter samples by label.
            idx_key: Column name used to get sample indices.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns: The number of samples in the specified cluster (and label if specified).

        Raises:
            ValueError: If only one of `label_key` or `label_value` is provided (both must be set together).
        """
        return GoldClusterizer.get_cluster_pxt_query(
            table=table,
            cluster_key=cluster_key,
            cluster_idx=cluster_idx,
            label_key=label_key,
            label_value=label_value,
            idx_key=idx_key,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        ).count()

    def _sequential_cluster(
        self,
        cluster_from: Table,
        cluster_table: Table,
        n_clusters: int,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Run sequential (single-process) clustering process.

        This private method handles label-stratified clustering if a label_key is configured,
        otherwise performs clustering on the full dataset. It delegates the actual clustering
        to _label_cluster.

        Args:
            cluster_from: The source table with vectorized data.
            cluster_table: The table to store clustering results.
            n_clusters: Number of clusters.

        """
        if self.label_key is not None:
            label_col = get_expr_from_column_name(cluster_table, self.label_key)
            label_values = [
                distinct_item[self.label_key]
                for distinct_item in cluster_table.select(label_col)
                .distinct()
                .collect()
            ]

            for label_idx, label_value in enumerate(label_values):
                label_still_to_cluster_count = GoldClusterizer.get_cluster_count(
                    table=cluster_table,
                    cluster_key=self.cluster_key,
                    label_key=self.label_key,
                    label_value=label_value,
                    restrict_to=restrict_to,
                    restriction_idx_key=restriction_idx_key,
                )
                if label_still_to_cluster_count == 0:
                    logger.info(
                        f"Label '{label_value}' already fully clustered, skipping."
                    )
                    continue

                self._cluster_label(
                    cluster_from,
                    cluster_table,
                    n_clusters,
                    label_value=label_value,
                    restrict_to=restrict_to,
                    restriction_idx_key=restriction_idx_key,
                )

        else:
            still_to_cluster_count = GoldClusterizer.get_cluster_count(
                table=cluster_table,
                cluster_key=self.cluster_key,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
            logger.info(
                f"Clustering {still_to_cluster_count} samples in {n_clusters} clusters."
            )
            self._cluster_label(
                cluster_from,
                cluster_table,
                n_clusters,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )

    def _cluster_label(
        self,
        cluster_from: Table,
        cluster_table: Table,
        n_clusters: int,
        label_value: str | None = None,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Perform clustering for a specific label or all data.

        This private method implements chunked clustering.
        It processes data in chunks to manage memory, applies optional dimensionality reduction,
        and updates the cluster table with clustered samples. Chunk assignments for the
        pending label/restriction population are saved before fitting any chunk. A complete
        saved assignment is reused; otherwise the full pending population is reassigned.

        Args:
            cluster_from: The source table with vectorized data.
            cluster_table: The table to store clustering results.
            n_clusters: Number of clusters.
            label_value: Optional label value to filter samples by label.

        Raises:
            ValueError: If an unexpected empty chunk is encountered during clustering.
        """
        cluster_col = get_expr_from_column_name(cluster_table, self.cluster_key)
        vectorized_col = get_expr_from_column_name(cluster_from, self.vectorized_key)
        idx_key = "idx" if self.force_same_cluster else "idx_vector"
        source_idx_col = get_expr_from_column_name(cluster_from, idx_key)
        cluster_idx_col = get_expr_from_column_name(cluster_table, idx_key)

        if label_value is not None:
            assert self.label_key is not None
            label_col = get_expr_from_column_name(cluster_table, self.label_key)
            available_query = (cluster_col == None) & (label_col == label_value)  # noqa: E712 E711
        else:
            available_query = cluster_col == None  # noqa: E711

        if restrict_to is not None:
            restricted_idx_col = get_expr_from_column_name(
                cluster_table, restriction_idx_key
            )
            available_query = available_query & restricted_idx_col.isin(restrict_to)

        to_cluster = cluster_table.where(available_query)
        to_cluster_vector_indices = [
            row["idx_vector"]
            for row in to_cluster.select(cluster_table.idx_vector).collect()
        ]
        available_for_clustering = len(to_cluster_vector_indices)
        if available_for_clustering == 0:
            logger.info(
                f"No samples to cluster for label '{label_value}'."
                if label_value is not None
                else "No samples to cluster."
            )
            return

        # define the chunk assignment in a view of the cluster table
        chunks_view = get_chunk_view(cluster_table)
        chunk_assignment = get_chunk_assignments_from_table(
            chunks_view,
            restrict_to=set(to_cluster_vector_indices),
            max_chunk_size=self.chunk,
            random_state=self.random_state,
        )

        for chunk_indices in chunk_assignment:
            to_cluster_from = cluster_from.where(
                cluster_from.idx_vector.isin(chunk_indices)
            ).select(vectorized_col, source_idx_col)

            if to_cluster_from.count() == 0:
                raise ValueError("Unexpected empty chunk for clustering.")

            to_cluster_for_chunk = [
                (
                    torch.from_numpy(sample[self.vectorized_key]),
                    torch.tensor(sample[idx_key]).unsqueeze(0),
                )
                for sample in to_cluster_from.collect()
            ]
            vectors_list, indices_list = map(list, zip(*to_cluster_for_chunk))
            vectors = torch.stack(vectors_list, dim=0)
            indices = torch.cat(indices_list, dim=0)

            if self.reducer is not None:
                vectors = (
                    self.reducer.fit_transform(vectors)
                    if isinstance(self.reducer, GoldReductionToolWithFit)
                    else self.reducer.transform(vectors)
                )

            cluster_assignment = self.clustering_tool.fit(vectors, n_clusters)

            # update table with cluster information
            for cluster_idx in set(cluster_assignment.tolist()):
                indices_in_cluster = indices[cluster_assignment == cluster_idx].tolist()
                set_value_to_idx_rows(
                    table=cluster_table,
                    col_expr=cluster_col,
                    idx_expr=cluster_idx_col,
                    indices=set(indices_in_cluster),
                    value=cluster_idx,
                )

    def _distributed_cluster(
        self,
        cluster_from: Table,
        cluster_table: Table,
        n_clusters: int,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Run distributed clustering process (not implemented).

        Args:
            cluster_from: The source table with vectorized data.
            cluster_table: The table to store the clustering results.
            n_clusters: Number of clusters.

        Raises:
            NotImplementedError: Always raised as distributed mode is not yet implemented.
        """
        raise NotImplementedError("Distributed clustering is not implemented yet.")
