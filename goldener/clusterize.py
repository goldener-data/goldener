"""Clustering of vectorized samples.

Clustering groups the vectorized samples in clusters, gathering similar content unless a random clustering is
used. The clusters are used to keep the variability of the data
when selecting or splitting it, and to balance the batches during training (`goldener.organize`).

- `GoldClusteringTool` is the abstract interface of the clustering algorithms.
- `GoldSKLearnClusteringTool` wraps a scikit-learn clustering estimator providing `predict` and `n_clusters`.
- `GoldRandomClusteringTool` chunks the data randomly into clusters of almost equal size.
- `GoldClusterizer` runs the clustering on a whole dataset of vectors, possibly in chunks, and stores the cluster
  assignments locally (one per vector by default, a sample with multiple vectors can then have multiple clusters).
  A companion view persists chunk membership for resumed clustering.
"""

import math
from abc import abstractmethod
from collections import defaultdict
from logging import getLogger
from typing import Callable, Any

import numpy as np
import pixeltable as pxt
from pixeltable import Query
from pixeltable.catalog import Table

import torch
from sklearn.base import ClusterMixin
from torch.utils.data import Dataset

from goldener.do import GoldDoerFromVectors, GoldTool
from goldener.profile import (
    GoldExtrapolator,
    GoldLinearExtrapolator,
    GoldQuadraticExtrapolator,
)
from goldener.pxt_utils import (
    set_value_to_idx_rows,
    GoldPxtTorchDataset,
    get_expr_from_column_name,
    assign_chunk,
    get_chunk_view,
)
from goldener.reduce import GoldReductionTool, GoldReductionToolWithFit
from goldener.utils import (
    validate_scalar,
    validate_batched_tensor,
)


logger = getLogger(__name__)


class GoldClusteringTool(GoldTool):
    """Run clustering on input vectors."""

    @property
    def memory_extrapolator(self) -> GoldExtrapolator:
        """Return the default extrapolator for clustering tools."""
        return GoldLinearExtrapolator()

    @property
    def default_probe_sizes(self) -> tuple[int, ...]:
        """Return default laptop-safe sample sizes used when probing memory usage."""
        return (256, 512, 1024, 2048)

    def run_memory_probe(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Run `fit` on synthetic probe vectors using the required `n_clusters` argument."""
        if "n_clusters" not in kwargs:
            raise ValueError(
                "Clustering memory probes require the `n_clusters` keyword argument."
            )
        n_clusters = kwargs["n_clusters"]
        validate_scalar(
            n_clusters,
            "n_clusters",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        return self.fit(x, n_clusters=n_clusters)

    def min_chunk_size(self, **kwargs: Any) -> int:
        """Return `n_clusters` as the minimum valid chunk size for clustering."""
        if "n_clusters" not in kwargs:
            raise ValueError(
                "Clustering memory probes require the `n_clusters` keyword argument."
            )
        n_clusters = kwargs["n_clusters"]
        validate_scalar(
            n_clusters,
            "n_clusters",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        return int(n_clusters)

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

    _EXTRAPOLATOR_BY_ESTIMATOR: dict[str, type[GoldExtrapolator]] = {
        "KMeans": GoldLinearExtrapolator,
        "MiniBatchKMeans": GoldLinearExtrapolator,
        "BisectingKMeans": GoldLinearExtrapolator,
        "Birch": GoldLinearExtrapolator,
        "AgglomerativeClustering": GoldQuadraticExtrapolator,
        "AffinityPropagation": GoldQuadraticExtrapolator,
        "OPTICS": GoldQuadraticExtrapolator,
        "SpectralClustering": GoldQuadraticExtrapolator,
    }

    @property
    def memory_extrapolator(self) -> GoldExtrapolator:
        """Return the extrapolator configured for the wrapped scikit-learn estimator."""
        for cls in type(self.tool).__mro__:
            extrapolator_cls = self._EXTRAPOLATOR_BY_ESTIMATOR.get(cls.__name__)
            if extrapolator_cls is not None:
                return extrapolator_cls()
        logger.warning(
            f"No memory extrapolator configured for estimator "
            f"'{type(self.tool).__name__}'; defaulting to GoldLinearExtrapolator."
        )
        return GoldLinearExtrapolator()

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


class GoldClusterizer(GoldDoerFromVectors):
    """Cluster data points from vectorized samples.

    Table rows or collated dictionaries must include nonnegative integer IDs
    `idx` (sample, may repeat) and `idx_vector` (unique), plus one finite floating-point
    vector per row under `vectorized_key`. Batches have shape `(B, D)`.
    Each fit must have enough vectors for the chosen clustering algorithm.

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
        include_tensors_in_table: Whether to keep the vectorized data in the cluster table.
            It is only applied if the cluster table is created from a Table (it is forced anyway for Dataset). Default is False.
        result_key: Column name to store the clustering value in the PixelTable table. Default is "cluster".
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

    _GOLD_INDEX_KEYS: frozenset[str] = frozenset({"idx", "idx_vector", "chunk"})

    _RESULT_TYPE: type = pxt.Int

    def __init__(
        self,
        table_path: str,
        clustering_tool: GoldClusteringTool,
        reducer: GoldReductionTool | None = None,
        chunk: int | None = None,
        collate_fn: Callable | None = None,
        vectorized_key: str = "vectorized",
        include_tensors_in_table: bool = False,
        result_key: str = "cluster",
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
            include_tensors_in_table: Whether to keep the vectorized data in the cluster table. Defaults to False.
                    It is only applied if the cluster table is created from a Table (it is forced anyway for Dataset).
            result_key: Column name to store the clustering value in the PixelTable table. Default is "cluster".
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
        if distribute:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldClusterizer."
            )
        self._distribute = distribute
        self.force_same_cluster = force_same_cluster
        super().__init__(
            result_key=result_key,
            vectorized_key=vectorized_key,
            chunk=chunk,
            random_state=random_state,
            include_tensors_in_table=include_tensors_in_table,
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
            cluster_from: Dataset or Table with `vectorized_key`, sample IDs in `idx`
                and unique vector IDs in `idx_vector` after collation.
            n_clusters: Number of clusters to create.
            restrict_to: Optional set of indices to restrict the clustering to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.
        Returns:
            A GoldPxtTorchDataset containing at least the clustering information in the `result_key` key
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
            cluster_from: Dataset or Table with `vectorized_key`, sample IDs in `idx`
                and unique vector IDs in `idx_vector` after collation.
            n_clusters: Number of clusters to create.
            restrict_to: Optional set of indices to restrict the clustering to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the clustering.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            A PixelTable Table containing at least the clustering information in the `result_key` column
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

        cluster_table = self.stage_source(
            cluster_from,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )
        if not isinstance(cluster_from, Table):
            cluster_from = cluster_table

        assert isinstance(cluster_from, Table)

        still_to_cluster_count = self.get_cluster_count(
            cluster_table,
            self.result_key,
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
                    cluster_key=self.result_key,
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
                cluster_key=self.result_key,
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
        cluster_col = get_expr_from_column_name(cluster_table, self.result_key)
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
