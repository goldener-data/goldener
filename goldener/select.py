"""Selection of the most representative subset of samples.

The selection finds a coresubset: a subset of samples representing at best the full dataset from its vectors. It is
used to choose the data to annotate and, by the `goldener.split.GoldSplitter`, to fill the sets of a split.

- `GoldSelectionTool` is the abstract interface of the coresubset selection algorithms.
- `GoldGreedyKernelPointsSelectionTool`, `GoldGreedyKCenterSelectionTool`, `GoldGreedyClosestPointSelectionTool`,
  `GoldGreedyFarthestPointSelectionTool`, `GoldZCoreSelectionTool`, and `GoldClusterComplexitySelectionTool`
  implement different selection algorithms.
- `ClusterComplexityType` and `WithinClusterSelectionStrategy` configure how
  `GoldClusterComplexitySelectionTool` scores clusters and picks samples within each cluster.
- `GoldSelector` runs the selection on a whole dataset of vectors, possibly in chunks, after a dimensionality
  reduction (`goldener.reduce`) or stratified by label, and stores the selected samples locally.
"""

import copy
import math
import sys
from abc import abstractmethod
from enum import Enum
from functools import partial
from logging import getLogger
from typing import TYPE_CHECKING, Callable, Any, Mapping

import numpy as np
import pixeltable as pxt
from pixeltable import Error, Query
from pixeltable.catalog import Table
from typing_extensions import assert_never

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from goldener.clusterize import (
    GoldClusteringTool,
    get_random_chunk_assignment,
)
from goldener.do import GoldDoerWithTable
from goldener.profile import GoldTool
from goldener.distance import (
    DistanceType,
    compute_cluster_centroids_and_intra_distances,
    compute_nearest_neighbor_distances,
)
from goldener.pxt_utils import (
    set_value_to_idx_rows,
    GoldPxtTorchDataset,
    get_expr_from_column_name,
    get_valid_table,
    make_batch_ready_for_table,
    check_pxt_table_has_primary_key,
    get_sample_row_from_idx,
)
from goldener.reduce import GoldReductionTool, GoldReductionToolWithFit
from goldener.torch_utils import get_dataset_sample_dict
from goldener.utils import (
    validate_scalar,
    validate_batched_tensor,
    filter_batch_from_indices,
    get_indices_with_labels,
    split_sampling_among_chunks,
    get_sampling_count_from_ratios,
    get_ratios_for_counts,
    force_non_zero_count,
)

if TYPE_CHECKING or sys.platform != "win32":
    import jax
    import jax.numpy as jnp
    from coreax import SupervisedData, ScalarValuedKernel
    from coreax.kernels import LinearKernel
    from coreax.solvers import GreedyKernelPoints

logger = getLogger(__name__)


def _coreax_is_available() -> bool:
    """Return whether Coreax can be used, which is not the case on Windows where it is not installed."""
    return sys.platform != "win32"


class GoldSelectionTool(GoldTool):
    """Run selection of a subset of data points from vectorized samples using a coresubset selection algorithm.

    Attributes:
        distance_func: The distance function to use for computing distances between points,
            determined by the `distance` parameter in the constructor.
    """

    def __init__(self, distance: DistanceType = DistanceType.EUCLIDEAN) -> None:
        self.distance_func = distance.distance_function

    @abstractmethod
    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of data points from the input data.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: The number of data points to select.
            anchors: Optional 2D torch.Tensor of anchor points to consider during selection.
                The shape should be (num_anchors, feature_dim). If provided, the selection will be performed
                with respect to these anchor points and it will affect the selection process.

        Returns:
            A list of row positions in `x`, not original dataset IDs.
        """


class GoldGreedyKernelPointsSelectionTool(GoldSelectionTool):
    """Coresubset selection using Coreax's GreedyKernelPoints solver.

    The solver is created at each request depending on the specified k points to select.

    With this method, the anchors are not used for the selection process.

    This tool is not available on Windows, where Coreax is not installed because its dependencies
    do not support Windows.

    Attributes:
        feature_kernel: The kernel to use for the GreedyKernelPoints solver.
        random_key: Random key for reproducibility in the GreedyKernelPoints solver.
        distance_func: Not used in this selection tool, included for compatibility with the base class.
    """

    def __init__(
        self,
        feature_kernel: "ScalarValuedKernel",
        random_key: int = 42,
        distance: DistanceType = DistanceType.EUCLIDEAN,
    ) -> None:
        """Initialize the GoldGreedyKernelPointsSelectionTool.

        Args:
            feature_kernel: The kernel to use for the GreedyKernelPoints solver.
            random_key: Random key for reproducibility in the GreedyKernelPoints solver. Default is 42.
            distance: Not used in this selection tool, included for compatibility with the base class.

        Raises:
            RuntimeError: If called on Windows, where Coreax is not available.
        """
        if not _coreax_is_available():
            raise RuntimeError(
                "GoldGreedyKernelPointsSelectionTool is not available on Windows because it relies on "
                "Coreax, which is not installed there. Use another GoldSelectionTool instead."
            )

        super().__init__(distance=distance)

        self.random_key = random_key
        self.feature_kernel = feature_kernel

    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of data points from the input data using greedy kernel point coresubset sampling.

        With this method, the anchors are not used for the selection process.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: The number of data points to select.
            anchors: Not used in this selection tool, included for compatibility with the base class.

        Returns:
            A list of row positions in `x`, not original dataset IDs.

        Raises:
            ValueError: If `x` is not a nonempty finite floating 2D tensor with positive
                feature width.
                If `k` is greater than the number of data points in `x`.
        """
        if anchors is not None:
            logger.info(
                "Anchors are provided but are not used in the GoldGreedyKernelPointsSelectionTool. "
                "The selection will be performed without considering the anchors."
            )

        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        x_len = len(x)
        if k > x_len:
            raise ValueError("k cannot be greater than the number of data points in x.")

        in_data = SupervisedData(
            data=jnp.array(x.numpy(force=True)), supervision=jnp.array(np.ones(len(x)))
        )
        solver: GreedyKernelPoints = GreedyKernelPoints(
            coreset_size=k,
            random_key=jax.random.key(self.random_key),
            feature_kernel=self.feature_kernel,
        )
        coreset, _ = solver.reduce(in_data)

        return coreset.unweighted_indices.tolist()


class GoldGreedyKCenterSelectionTool(GoldSelectionTool):
    """Create a coresubset from selecting with the K Center greedy algorithm.

    This is a greedy algorithm that selects iteratively the farthest to the already selected points
    among the not selected points. The first center is selected as the point with
    the largest aggregated distance to all the other points.

    Attributes:
        device: The torch device to use for computations.
        distance_func: The distance function to use for computing distances between points,
            determined by the `distance` parameter in the constructor.
    """

    def __init__(
        self,
        device: torch.device | str,
        distance: DistanceType = DistanceType.EUCLIDEAN,
    ) -> None:
        """Initialize the GoldGreedyKCenterSelectionTool.

        Args:
            device: The torch device to use for computations.
            distance: The distance type to use for selection.
        """
        super().__init__(distance=distance)

        self.device = device

    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of data points from the input data by choosing iteratively the point
        with the farthest nearest neighbors among the not selected points.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: The number of data points to select.
            anchors: Optional 2D torch.Tensor of anchor points to consider during selection.
                The shape should be (num_anchors, feature_dim). If provided, the selection
                will be performed with respect to these anchor points and it will affect the selection process.

        Returns:
            A list of row positions in `x`, not original dataset IDs.

        Raises:
            ValueError:
                If `x` is not a nonempty finite floating 2D tensor with positive
                feature width.
                If `k` is greater than the number of data points in `x`.
        """
        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        x_len = len(x)
        if k > x_len:
            raise ValueError("k cannot be greater than the number of data points in x.")

        if k == x_len:
            return list(range(x_len))

        x = x.to(self.device)
        if anchors is not None:
            anchors = anchors.to(device=self.device, dtype=x.dtype)
            x = torch.cat([anchors, x], dim=0)

        sample_to_sample_distance = self.distance_func(x, x)

        selected_indices = []
        anchor_len = len(anchors) if anchors is not None else 0

        # initialize the distances for the first selected points
        # this will be updated iteratively to always take points farther to the already selected ones
        if anchors is None or anchor_len == 0:
            # the first point is the one with the largest aggregated distance to all the other points
            first_idx = int(sample_to_sample_distance.norm(dim=1).argmax().item())
            selected_indices.append(first_idx)
            if k == 1:
                return selected_indices

            # the next points are selected iteratively as the ones
            # with the largest distance to the already selected points
            distances = sample_to_sample_distance[first_idx]
        else:
            # setup distances with respect to anchors
            # all anchors are considered as already selected,
            # the first point will be the one with the largest distance to its closest anchor
            for idx_anchor in range(len(anchors)):
                distances_to_next = sample_to_sample_distance[idx_anchor]
                if idx_anchor == 0:
                    distances = distances_to_next
                else:
                    distances = (
                        torch.stack([distances, distances_to_next]).min(dim=0).values
                    )
            distances[:anchor_len] = float(
                "-inf"
            )  # set distance to anchors to -inf to avoid selecting them

        still_to_select = k - 1 if anchors is None or anchor_len == 0 else k
        for _ in range(still_to_select):
            next_idx = int(distances.argmax().item())

            selected_indices.append(
                next_idx - anchor_len
            )  # remove the anchor offset if anchors are provided

            distances_to_next = sample_to_sample_distance[next_idx]
            distances = torch.stack([distances, distances_to_next]).min(dim=0).values

        return selected_indices


class GoldGreedyClosestPointSelectionTool(GoldSelectionTool):
    """Create a coresubset from selecting the closest points iteratively.

    This is a greedy algorithm that selects iteratively the point with the closest nearest neighbors
    among the not selected points.

    With this method, the anchors are not used for the selection process.

    Attributes:
        device: The torch device to use for computations.
    """

    def __init__(
        self,
        device: torch.device | str,
        distance: DistanceType = DistanceType.EUCLIDEAN,
    ) -> None:
        """Initialize the GoldGreedyClosestPointSelectionTool.

        Args:
            device: The torch device to use for computations.
            distance: The distance type to use for selection.
        """
        super().__init__(distance=distance)

        self.device = device

    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of data points from the input data by choosing iteratively the point
        with the closest nearest neighbors among the not selected points.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: The number of data points to select.
            anchors: Not used in this selection tool, included for compatibility with the base class.

        Returns:
            A list of row positions in `x`, not original dataset IDs.

        Raises:
            ValueError:
                If `x` is not a nonempty finite floating 2D tensor with positive
                feature width.
                If `k` is greater than the number of data points in `x`.
        """
        if anchors is not None:
            logger.info(
                "Anchors are provided but are not used in the GoldGreedyClosestPointSelectionTool. "
                "The selection will be performed without considering the anchors."
            )

        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        x_len = len(x)
        if k > x_len:
            raise ValueError("k cannot be greater than the number of data points in x.")

        if k == x_len:
            return list(range(x_len))

        x = x.to(self.device)

        selected_indices: list[int] = []
        remaining_indices = set(range(len(x)))

        for _ in range(k):
            remaining_indices_as_list = list(remaining_indices)
            remaining_vectors = x[remaining_indices_as_list]

            distance = self.distance_func(remaining_vectors, remaining_vectors)
            distance = (
                distance
                + torch.eye(len(remaining_vectors), device=x.device, dtype=x.dtype)
                * distance.max()
            )  # set self-distance to max

            point_with_closest = int(distance.min(dim=1).values.argmin().item())
            index_in_original = remaining_indices_as_list[point_with_closest]

            selected_indices.append(index_in_original)
            remaining_indices.remove(index_in_original)

        return selected_indices


class GoldGreedyFarthestPointSelectionTool(GoldSelectionTool):
    """Create a coresubset from selecting the farthest points iteratively.

    This is a greedy algorithm that selects iteratively the point with the farthest nearest neighbors
    among the not selected points.

    With this method, the anchors are not used for the selection process.

    Attributes:
        device: The torch device to use for computations.
        distance_func: The distance function to use for computing distances between points,
            determined by the `distance` parameter in the constructor.
    """

    def __init__(
        self,
        device: torch.device | str,
        distance: DistanceType = DistanceType.EUCLIDEAN,
    ) -> None:
        """Initialize the GoldGreedyFarthestPointSelectionTool.

        Args:
            device: The torch device to use for computations.
            distance: The distance type to use for selection.
        """
        super().__init__(distance=distance)

        self.device = device

    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of data points from the input data by choosing iteratively the point
        with the farthest nearest neighbors among the not selected points.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: The number of data points to select.
            anchors: Not used in this selection tool, included for compatibility with the base class.

        Returns:
            A list of row positions in `x`, not original dataset IDs.

        Raises:
            ValueError:
                If `x` is not a nonempty finite floating 2D tensor with positive
                feature width.
                If `k` is greater than the number of data points in `x`.
        """
        if anchors is not None:
            logger.info(
                "Anchors are provided but are not used in the GoldGreedyFarthestPointSelectionTool. "
                "The selection will be performed without considering the anchors."
            )

        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        x_len = len(x)
        if k > x_len:
            raise ValueError("k cannot be greater than the number of data points in x.")

        if k == x_len:
            return list(range(x_len))

        x = x.to(self.device)

        selected_indices: list[int] = []
        remaining_indices = set(range(len(x)))

        for _ in range(k):
            remaining_indices_as_list = list(remaining_indices)
            remaining_vectors = x[remaining_indices_as_list]

            distance = self.distance_func(remaining_vectors, remaining_vectors)
            distance = (
                distance
                + torch.eye(len(remaining_vectors), device=x.device, dtype=x.dtype)
                * distance.max()
            )  # set self-distance to max
            point_with_farthest = int(distance.min(dim=1).values.argmax().item())
            index_in_original = remaining_indices_as_list[point_with_farthest]

            selected_indices.append(index_in_original)
            remaining_indices.remove(index_in_original)

        return selected_indices


class GoldZCoreSelectionTool(GoldSelectionTool):
    """Create a coresubset from selecting with the ZCore algorithm.

    This algorithm compute a score of coverage penalized by a redundancy penalty for each point
    and select the points with the highest score.

    This selection tool is inspired from [Zero-Shot Coreset Selection via Iterative Subspace Sampling](https://arxiv.org/pdf/2411.15349).

    Attributes:
        device: The torch device to use for computations.
        distance_func: The distance function to use for computing distances between points
        n_dim_for_score: The number of dimensions to use when computing the coverage score and redundancy penalty. Default is 2.
        n_random_anchors: The number of random anchors to use for computing the coverage score. Default is 2 million.
        n_redundancy: The number of closest points to consider for the redundancy penalty. Default is 1000.
        redundancy_scale: The scale factor for the redundancy penalty. Default is 4.
        eps: A small value to avoid division by zero in the redundancy penalty. Default is 1e-8.
        random_state: Optional random state for reproducibility when generating random anchors. Default is None.
    """

    def __init__(
        self,
        device: torch.device | str,
        distance: DistanceType = DistanceType.EUCLIDEAN,
        n_dim_for_score: int = 2,
        n_random_anchors: int = int(2e6),
        n_redundancy: int = 1000,
        redundancy_scale: int = 4,
        eps: float = 1e-8,
        random_state: int | None = None,
    ) -> None:
        """Initialize the GoldZCoreSelectionTool.

        Args:
            device: The torch device to use for computations.
            distance: The distance type to use for selection.
            n_dim_for_score: The number of dimensions to use when computing the coverage score and redundancy penalty. Default is 2.
            n_random_anchors: The number of random anchors to use for computing the coverage score. Default is 2 million.
            n_redundancy: The number of closest points to consider for the redundancy penalty. Default is 1000.
            redundancy_scale: The scale factor for the redundancy penalty. Default is 4.
            eps: A small value to avoid division by zero in the redundancy penalty. Default is 1e-8.
            random_state: Optional random state for reproducibility when generating random anchors. Default is None.

        Raises:
            ValueError: If `n_dim_for_score` is not a positive integer.
                If `n_random_anchors` is not a positive integer.
                If `eps` is not a positive float.
        """
        super().__init__(distance=distance)

        self.device = device
        validate_scalar(
            n_dim_for_score,
            "n_dim_for_score",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        self.n_dim_for_score = n_dim_for_score

        validate_scalar(
            n_random_anchors,
            "n_random_anchors",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        self.n_random_anchors = n_random_anchors
        self.n_redundancy = n_redundancy
        self.redundancy_scale = redundancy_scale

        if eps <= 0:
            raise ValueError("eps must be a positive float.")
        self.eps = eps
        self.np_generator = np.random.default_rng(seed=random_state)

    @property
    def random_state(self) -> Mapping[str, Any]:
        """Return a copy of the current random generator state.

        Reading this property does not advance the generator. The copy is the
        current `numpy.random.Generator` bit generator state, as returned by
        `numpy.random.Generator.bit_generator.state`. It is not the seed passed
        to `__init__`.

        Returns:
            A copy of the current random generator state.
        """
        return self.np_generator.bit_generator.state

    def update_random_state(self, state: Mapping[str, Any]) -> None:
        """Restore the random generator state from a previous snapshot.

        The next `select` uses the restored state.

        Args:
            state: Random state, as returned by `random_state`.
        """
        self.np_generator.bit_generator.state = state

    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of data points from the ZCore algorithm.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: The number of data points to select.
            anchors: This selection tool does not use anchors, included for compatibility with the base class.

        Returns:
            A list of row positions in `x`, not original dataset IDs.

        Raises:
            ValueError:
                If `x` is not a nonempty finite floating 2D tensor with positive
                feature width.
                If `k` is greater than the number of data points in `x`.
                if `n_dim_for_score` is greater than the number of dimensions in `x`.
        """
        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        x_len = len(x)
        if k > x_len:
            raise ValueError("k cannot be greater than the number of data points in x.")

        if k == x_len:
            return list(range(x_len))

        n_total_dim = x.shape[1]
        if self.n_dim_for_score > n_total_dim:
            raise ValueError(
                f"n_dim_for_score cannot be greater than the number of dimensions in x. "
                f"Got n_dim_for_score={self.n_dim_for_score} and x.shape[1]={n_total_dim}."
            )

        # to generate the random anchors, the range of values for each
        # dimension allows to set up the triangular distribution
        min_channel_values = x.min(dim=0).values.cpu().numpy()
        max_channel_values = x.max(dim=0).values.cpu().numpy()
        med_channel_values = x.median(dim=0).values.cpu().numpy()

        x = x.to(self.device)
        scores = torch.zeros(len(x), device=self.device)
        for _ in range(self.n_random_anchors):
            random_dims = self.np_generator.choice(
                n_total_dim, size=self.n_dim_for_score, replace=False
            ).tolist()
            reduced_x = x[:, random_dims]
            # coverage score
            # increase the score for the point closest to the random anchor
            random_anchor = self.np_generator.triangular(
                left=min_channel_values[random_dims],
                mode=med_channel_values[random_dims],
                right=max_channel_values[random_dims],
            )
            dist_to_anchor = self.distance_func(
                reduced_x,
                torch.from_numpy(random_anchor)
                .to(device=self.device, dtype=x.dtype)
                .unsqueeze(0),
            )
            closest_to_anchor_idx = dist_to_anchor.argmin(dim=0)
            scores[closest_to_anchor_idx] += 1

            # redundancy score
            # points closest to the favorized point are penalized to avoid selecting points in dense areas
            if self.n_redundancy <= 0 or self.redundancy_scale == 0:
                continue

            closest_sample = x[closest_to_anchor_idx, random_dims]
            dist_to_closest = self.distance_func(
                reduced_x, closest_sample.unsqueeze(0)
            ).squeeze()
            closest_to_farthest_indices = dist_to_closest.argsort(dim=0)[
                1 : self.n_redundancy + 1
            ].squeeze()  # exclude itself and keep only first ones
            redundancy_penalty = 1 / (
                (dist_to_closest[closest_to_farthest_indices] + self.eps)
                * self.redundancy_scale
            )
            redundancy_penalty /= redundancy_penalty.sum()  # normalize the redundancy penalty to not have too much impact on the score
            scores[closest_to_farthest_indices] -= redundancy_penalty

        return scores.argsort(descending=True)[:k].cpu().tolist()


class ClusterComplexityType(Enum):
    """Cluster complexity metrics for weighting per-cluster selection budgets.

    INTRA_DISTANCE: Scores each cluster solely by its mean distance to its centroid (`d_intra`).
    INTER_AND_INTRA: Multiplies `d_intra` by the distance to the nearest other cluster
        centroid (`d_inter`), giving more budget to clusters that are both spread out
        and isolated.
    """

    INTRA_DISTANCE = "intra_distance"
    INTER_AND_INTRA = "inter_and_intra"

    @staticmethod
    def _intra_complexity(
        d_intra: torch.Tensor,
        centroids: torch.Tensor,
    ) -> torch.Tensor:
        """Return intra-cluster dispersion as the cluster complexity score."""
        return d_intra

    @staticmethod
    def _inter_and_intra_complexity(
        d_intra: torch.Tensor,
        centroids: torch.Tensor,
        distance_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Multiply intra-cluster dispersion by nearest-neighbor centroid distance."""
        if len(centroids) <= 1:
            return d_intra
        return d_intra * compute_nearest_neighbor_distances(centroids, distance_func)

    def build_complexity_function(
        self,
        distance_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Build the complexity scoring callable bound to `distance_func`."""
        if self is ClusterComplexityType.INTRA_DISTANCE:
            return self._intra_complexity
        elif self is ClusterComplexityType.INTER_AND_INTRA:
            return partial(
                self._inter_and_intra_complexity,
                distance_func=distance_func,
            )
        else:
            assert_never(self)


class WithinClusterSelectionStrategy(Enum):
    """Strategies for choosing samples inside each cluster once its budget is set.

    DROP_PROTOTYPICAL: Keeps the samples farthest from the cluster centroid, pruning
        redundant prototypical points near the center.
    RANDOM: Samples uniformly without replacement using the tool's NumPy generator.
    KCENTER: Delegates to `GoldGreedyKCenterSelectionTool` on each cluster's vectors
        (passing any anchors assigned to that cluster).
    """

    DROP_PROTOTYPICAL = "drop_prototypical"
    RANDOM = "random"
    KCENTER = "kcenter"

    @staticmethod
    def _select_drop_prototypical(
        cluster_x: torch.Tensor,
        dists_to_centroid: torch.Tensor,
        budget: int,
        cluster_anchors: torch.Tensor | None,
    ) -> list[int]:
        """Keep the `budget` cluster members farthest from the cluster centroid."""
        return torch.topk(dists_to_centroid, k=budget, largest=True).indices.tolist()

    @staticmethod
    def _select_random(
        cluster_x: torch.Tensor,
        dists_to_centroid: torch.Tensor,
        budget: int,
        cluster_anchors: torch.Tensor | None,
        np_generator: np.random.Generator,
    ) -> list[int]:
        """Sample `budget` cluster members uniformly without replacement."""
        return np_generator.choice(len(cluster_x), size=budget, replace=False).tolist()

    @staticmethod
    def _select_kcenter(
        cluster_x: torch.Tensor,
        dists_to_centroid: torch.Tensor,
        budget: int,
        cluster_anchors: torch.Tensor | None,
        kcenter_tool: GoldGreedyKCenterSelectionTool,
    ) -> list[int]:
        """Select `budget` cluster members via greedy k-center, accounting for cluster anchors."""
        return kcenter_tool.select(cluster_x, k=budget, anchors=cluster_anchors)

    def build_selection_function(
        self,
        device: torch.device | str,
        distance: DistanceType,
        np_generator: np.random.Generator,
    ) -> Callable[[torch.Tensor, torch.Tensor, int, torch.Tensor | None], list[int]]:
        """Build the within-cluster selection callable bound to the tool's configuration."""
        if self is WithinClusterSelectionStrategy.DROP_PROTOTYPICAL:
            return self._select_drop_prototypical
        elif self is WithinClusterSelectionStrategy.RANDOM:
            return partial(self._select_random, np_generator=np_generator)
        elif self is WithinClusterSelectionStrategy.KCENTER:
            return partial(
                self._select_kcenter,
                kcenter_tool=GoldGreedyKCenterSelectionTool(
                    device=device,
                    distance=distance,
                ),
            )
        else:
            assert_never(self)


class GoldClusterComplexitySelectionTool(GoldSelectionTool):
    """Select a coresubset with per-cluster budgets weighted by cluster complexity.

    Vectors are first partitioned into clusters with `clustering_tool`. Each non-empty
    cluster is scored according to `complexity`:
    - `ClusterComplexityType.INTRA_DISTANCE`: uses each cluster's mean distance to its
      centroid (`d_intra`; `0.0` for singleton clusters).
    - `ClusterComplexityType.INTER_AND_INTRA`: multiplies `d_intra` by the distance to
      the nearest other cluster centroid (`d_inter`), favoring clusters that are both
      spread out and isolated.

    Complexity scores are converted to per-cluster integer budgets through max-shifted
    softmax weighting (`(scores - scores.max()) / temperature`) using round-by-round
    capacity capping and surplus redistribution via `get_sampling_count_from_ratios`.
    When `anchors` are provided, each anchor is assigned to its nearest cluster centroid,
    anchors are included in cluster capacities over `k + len(anchors)`, and per-cluster
    anchor counts are subtracted so that exactly `k` new rows are selected from `x`.

    Within each cluster, samples are chosen according to `within_cluster`:
    - `WithinClusterSelectionStrategy.DROP_PROTOTYPICAL`: keeps the samples farthest from
      the cluster centroid.
    - `WithinClusterSelectionStrategy.RANDOM`: draws samples uniformly without replacement
      using `np_generator`.
    - `WithinClusterSelectionStrategy.KCENTER`: delegates to `GoldGreedyKCenterSelectionTool`
      on each cluster's vectors, passing any anchors assigned to that cluster.

    Randomness in `np_generator` and in a composed clustering tool exposing
    `random_state`/`update_random_state` can be snapshotted with `random_state` and
    restored with `update_random_state`.

    Attributes:
        clustering_tool: The `GoldClusteringTool` used to cluster input vectors.
        n_clusters: Requested number of clusters, or `None` to default to
            `max(1, round(sqrt(len(x))))` per call.
        complexity: `ClusterComplexityType` controlling cluster complexity scoring.
        complexity_func: Bound callable evaluating cluster complexity scores.
        within_cluster: `WithinClusterSelectionStrategy` controlling within-cluster
            sampling.
        within_cluster_func: Bound callable selecting local indices within one cluster.
        temperature: Positive softmax temperature controlling how sharply budgets
            concentrate on high-complexity clusters.
        distance_func: Pairwise distance callable derived from `distance`.
        device: The torch device used for tensor computations.
        np_generator: Internal `numpy.random.Generator` used for random within-cluster
            sampling.
    """

    def __init__(
        self,
        clustering_tool: GoldClusteringTool,
        n_clusters: int | None = None,
        complexity: ClusterComplexityType = ClusterComplexityType.INTER_AND_INTRA,
        within_cluster: WithinClusterSelectionStrategy = (
            WithinClusterSelectionStrategy.DROP_PROTOTYPICAL
        ),
        temperature: float = 0.1,
        distance: DistanceType = DistanceType.COSINE,
        device: torch.device | str = "cpu",
        random_state: int | None = None,
    ) -> None:
        """Initialize the GoldClusterComplexitySelectionTool.

        Args:
            clustering_tool: The `GoldClusteringTool` instance used to cluster input
                vectors.
            n_clusters: Positive number of clusters to form, or `None` to compute
                `max(1, round(sqrt(len(x))))` per call.
            complexity: Cluster complexity metric from `ClusterComplexityType`.
                Defaults to `ClusterComplexityType.INTER_AND_INTRA`.
            within_cluster: Within-cluster selection strategy from
                `WithinClusterSelectionStrategy`. Defaults to
                `WithinClusterSelectionStrategy.DROP_PROTOTYPICAL`.
            temperature: Positive finite float temperature for softmax budget
                weighting. Defaults to `0.1`.
            distance: Distance metric used for cluster distances and within-cluster
                selection. Defaults to `DistanceType.COSINE`.
            device: Torch device used for tensor computations. Defaults to `"cpu"`.
            random_state: Optional nonnegative integer seed for reproducibility of
                random within-cluster sampling.

        Raises:
            ValueError: If `n_clusters`, `temperature`, or `random_state` is invalid.
        """
        validate_scalar(
            n_clusters,
            "n_clusters",
            kind="integer",
            allow_none=True,
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            temperature,
            "temperature",
            kind="real",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            random_state,
            "random_state",
            kind="integer",
            allow_none=True,
            require_nonnegative=True,
            allow_zero=True,
        )

        super().__init__(distance=distance)

        self.clustering_tool = clustering_tool
        self.n_clusters = n_clusters
        self.temperature = float(temperature)
        self.device = device
        self.np_generator = np.random.default_rng(seed=random_state)
        self.complexity = complexity
        self.complexity_func = complexity.build_complexity_function(self.distance_func)
        self.within_cluster = within_cluster
        self.within_cluster_func = within_cluster.build_selection_function(
            device=self.device,
            distance=distance,
            np_generator=self.np_generator,
        )

    @property
    def random_state(self) -> dict[str, Any]:
        """Return an independent snapshot of this tool's random state.

        Reading this property does not advance randomness. The snapshot includes
        the internal NumPy generator state and, when supported, the composed
        `clustering_tool` random state. It is not the seed passed to `__init__`.

        Returns:
            A dictionary snapshot of the current random state.
        """
        state: dict[str, Any] = {
            "generator": copy.deepcopy(self.np_generator.bit_generator.state),
        }
        clustering_state = getattr(self.clustering_tool, "random_state", None)
        if clustering_state is not None:
            state["clustering_tool"] = copy.deepcopy(clustering_state)
        return state

    def update_random_state(self, state: Mapping[str, Any]) -> None:
        """Restore this tool's random state from a previous snapshot.

        Args:
            state: Snapshot previously returned by `random_state`.

        Raises:
            ValueError: If `state` is missing `'generator'` or includes a
                `'clustering_tool'` state when `clustering_tool` does not support
                restoring random state.
        """
        if "generator" not in state:
            raise ValueError("state must contain a 'generator' entry.")
        self.np_generator.bit_generator.state = copy.deepcopy(state["generator"])
        if "clustering_tool" in state:
            if not hasattr(self.clustering_tool, "update_random_state"):
                raise ValueError(
                    "The configured clustering_tool does not support updating its random state."
                )
            self.clustering_tool.update_random_state(
                copy.deepcopy(state["clustering_tool"])
            )

    def _allocate_budgets(
        self,
        scores: torch.Tensor,
        capacities: list[int],
        total_budget: int,
    ) -> list[int]:
        """Allocate integer per-cluster budgets from complexity scores with round-by-round capping."""
        if total_budget <= 0:
            raise ValueError("total_budget must be a positive integer.")
        if total_budget > sum(capacities):
            raise ValueError(
                f"total_budget ({total_budget}) cannot exceed total capacity ({sum(capacities)})."
            )

        budgets = [0] * len(capacities)
        remaining_budget = total_budget
        active = [i for i, cap in enumerate(capacities) if cap > 0]

        while remaining_budget > 0 and active:
            active_scores = scores[active].to(dtype=torch.float64)
            probs = torch.softmax(
                (active_scores - active_scores.max()) / self.temperature, dim=0
            ).tolist()
            ratios = {idx: prob for idx, prob in zip(active, probs)}
            round_counts = get_sampling_count_from_ratios(
                ratios=ratios,
                sampling_size=remaining_budget,
                force_non_zero=False,
            )

            next_active: list[int] = []
            for idx in active:
                available = capacities[idx] - budgets[idx]
                assigned = min(round_counts[idx], available)
                budgets[idx] += assigned
                remaining_budget -= assigned
                if budgets[idx] < capacities[idx]:
                    next_active.append(idx)
            active = next_active

        return budgets

    def _compute_budgets_with_anchors(
        self,
        scores: torch.Tensor,
        capacities: list[int],
        k: int,
        anchor_counts: list[int],
    ) -> list[int]:
        """Compute per-cluster budgets of `k` new samples accounting for assigned anchors."""
        combined_capacities = [
            cap + anchor_count for cap, anchor_count in zip(capacities, anchor_counts)
        ]
        combined_budgets = self._allocate_budgets(
            scores=scores,
            capacities=combined_capacities,
            total_budget=k + sum(anchor_counts),
        )
        new_budgets = [
            max(0, combined_budget - anchor_count)
            for combined_budget, anchor_count in zip(combined_budgets, anchor_counts)
        ]
        remaining_total = sum(new_budgets)
        if remaining_total == k:
            return new_budgets

        positive_ratios = {
            idx: count / remaining_total
            for idx, count in enumerate(new_budgets)
            if count > 0
        }
        redistributed = get_sampling_count_from_ratios(
            ratios=positive_ratios,
            sampling_size=k,
            force_non_zero=False,
        )
        return [redistributed.get(idx, 0) for idx in range(len(capacities))]

    def _select_for_clusters(
        self,
        x: torch.Tensor,
        cluster_indices_list: list[torch.Tensor],
        dists_to_centroid_list: list[torch.Tensor],
        budgets: list[int],
        anchors: torch.Tensor | None = None,
        anchor_assignments: torch.Tensor | None = None,
    ) -> list[int]:
        """Select row positions from each cluster according to its budget and strategy."""
        selected_indices: list[int] = []
        needs_cluster_anchors = (
            anchors is not None
            and anchor_assignments is not None
            and self.within_cluster is WithinClusterSelectionStrategy.KCENTER
        )

        for cluster_pos, (cluster_indices, budget) in enumerate(
            zip(cluster_indices_list, budgets)
        ):
            if budget <= 0:
                continue
            cluster_size = len(cluster_indices)
            if budget > cluster_size:
                raise ValueError(
                    f"Cluster {cluster_pos} budget ({budget}) exceeds cluster size ({cluster_size})."
                )
            if budget == cluster_size:
                selected_indices.extend(cluster_indices.tolist())
                continue

            cluster_anchors: torch.Tensor | None = None
            if needs_cluster_anchors:
                assert anchors is not None and anchor_assignments is not None
                anchor_mask = anchor_assignments == cluster_pos
                if anchor_mask.any():
                    cluster_anchors = anchors[anchor_mask]

            local_positions = self.within_cluster_func(
                x[cluster_indices],
                dists_to_centroid_list[cluster_pos],
                budget,
                cluster_anchors,
            )
            selected_indices.extend(
                int(cluster_indices[pos].item()) for pos in local_positions
            )

        return selected_indices

    def select(
        self,
        x: torch.Tensor,
        k: int,
        anchors: torch.Tensor | None = None,
    ) -> list[int]:
        """Select a subset of vectors with per-cluster budgets set by cluster complexity.

        Args:
            x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`
                with positive feature width. Each row represents one vector.
            k: Positive integer number of data points to select from `x`, at most
                `len(x)`. When `k == len(x)`, returns `list(range(len(x)))`.
            anchors: Optional nonempty finite floating 2D tensor shaped
                `(num_anchors, feature_dim)` of already-selected anchor points.

        Returns:
            A list of `k` distinct row positions in `x`, not original dataset IDs.

        Raises:
            ValueError: If `x` or `anchors` is not a valid 2D finite floating tensor,
                if `anchors` has a different feature width than `x`, if `k` is not a
                positive integer or exceeds `len(x)`, or if `n_clusters` exceeds `len(x)`.
        """
        validate_batched_tensor(
            x,
            2,
            None,
            self.__class__.__name__,
            kind="floating",
        )
        validate_scalar(
            k,
            "k",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_batched_tensor(
            anchors,
            2,
            None,
            "anchors",
            kind="floating",
            allow_none=True,
        )
        if anchors is not None and anchors.shape[1] != x.shape[1]:
            raise ValueError(
                f"anchors must have the same feature dimension as x ({x.shape[1]}), "
                f"got {anchors.shape[1]}."
            )

        x_len = len(x)
        if k > x_len:
            raise ValueError("k cannot be greater than the number of data points in x.")
        if k == x_len:
            return list(range(x_len))

        if self.n_clusters is not None:
            if self.n_clusters > x_len:
                raise ValueError(
                    f"n_clusters ({self.n_clusters}) cannot be greater than "
                    f"the number of data points in x ({x_len})."
                )
            n_clusters = self.n_clusters
        else:
            n_clusters = min(x_len, max(1, round(math.sqrt(x_len))))

        clusters = self.clustering_tool.fit(x, n_clusters)
        x = x.to(self.device)

        (
            cluster_indices_list,
            centroids,
            dists_to_centroid_list,
            d_intra,
        ) = compute_cluster_centroids_and_intra_distances(
            x, clusters, self.distance_func
        )
        scores = self.complexity_func(d_intra, centroids)
        capacities = [len(indices) for indices in cluster_indices_list]

        anchor_assignments: torch.Tensor | None = None
        if anchors is not None:
            anchors = anchors.to(device=centroids.device, dtype=centroids.dtype)
            anchor_assignments = self.distance_func(anchors, centroids).argmin(dim=1)
            anchor_counts = torch.bincount(
                anchor_assignments, minlength=len(centroids)
            ).tolist()
            budgets = self._compute_budgets_with_anchors(
                scores=scores,
                capacities=capacities,
                k=k,
                anchor_counts=anchor_counts,
            )
        else:
            budgets = self._allocate_budgets(
                scores=scores,
                capacities=capacities,
                total_budget=k,
            )

        return self._select_for_clusters(
            x=x,
            cluster_indices_list=cluster_indices_list,
            dists_to_centroid_list=dists_to_centroid_list,
            budgets=budgets,
            anchors=anchors,
            anchor_assignments=anchor_assignments,
        )


class GoldSelector(GoldDoerWithTable):
    """Select a subset of data points from vectorized samples.

    The GoldSelector processes a dataset or PixelTable table to perform coresubset selection using a
    selection algorithm on already vectorized representations. The selection results are stored
    in a local PixelTable table (specified by `table_path`) so that the selection process is idempotent:
    calling the same operation multiple times will not duplicate or recompute selections that are already
    present in the table.

    If the dataset is too big to fit into memory or the coresubset selection algorithm is too
    computationally expensive, the coresubset selection can be performed in chunks.
    All torch tensors will be converted to numpy arrays before saving.

    The selection can operate in a sequential (single-process) mode or a
    distributed mode (not implemented). The table schema is created/validated automatically and will include
    minimal indexing columns (`idx`, `idx_vector`) required to link selected samples back to
    their originating data points.

    Attributes:
        table_path: Path to the PixelTable table where selection results will be stored locally.
        selection_tool: The GoldSelectionTool implementing the selection algorithm.
        reducer: Optional GoldReductionTool instance for dimensionality reduction before selection.
        chunk: Optional chunk size for processing data in chunks to reduce memory consumption.
        collate_fn: Optional function to collate dataset samples into batches composed of
            dictionaries with at least the key specified by `vectorized_key` returning a PyTorch Tensor.
            If None, `collate_keeping_sequences_as_sequences` is used, which preserves sequence-valued
            fields as one sequence per sample.
        vectorized_key: Key in the batch dictionary that contains the vectorized data for selection. Default is "vectorized".
        include_vectorized_in_table: Whether to include the vectorized data in the selection table. Defaults to False.
            When an existing selection table was created without it, the vectors of the rows already in the
            table are read from the source table and filled in, keeping their selection and metadata.
        It is only applied if the cluster table is created from a Table (it is forced anyway for Dataset).
        selection_key: Column name to store the selection value in the PixelTable table. Default is "selected".
        label_key: Optional key for label-based stratified selection.
        exclude_labels: Optional set of label strings to exclude from selection. Default is None.
        to_keep_schema: Optional dictionary defining additional columns to keep from the original dataset/table
            into the selection table. The keys are the column names and the values are the PixelTable types.
        min_pxt_insert_size: Minimum number of rows to accumulate before inserting into PixelTable. Default is 100.
        batch_size: Batch size used when iterating over the data.
        num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
        allow_existing: If False, an error will be raised when the table already exists. Default is True.
        distribute: Whether to use distributed processing for selection and table population. Not implemented yet. Default is False.
        drop_table: Whether to drop the selection table after creating the dataset with selection results. It is only applied
            when using `select_in_dataset`. Default is False.
        max_batches: Optional maximum number of batches to process. Useful for testing on a small subset of the dataset.
        random_state: Optional random state for reproducibility during chunk assignment. Default is None.
    """

    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }

    def __init__(
        self,
        table_path: str,
        selection_tool: GoldSelectionTool | None = None,
        reducer: GoldReductionTool | None = None,
        chunk: int | None = None,
        collate_fn: Callable | None = None,
        vectorized_key: str = "vectorized",
        include_vectorized_in_table: bool = False,
        selection_key: str = "selected",
        label_key: str | None = None,
        exclude_labels: set[str] | None = None,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        drop_table: bool = False,
        max_batches: int | None = None,
        random_state: int | None = None,
    ) -> None:
        """Initialize the GoldSelector.

        Args:
            table_path: Path to store the PixelTable table.
            selection_tool: The GoldSelectionTool implementing the selection algorithm. If None, a
                `GoldGreedyKernelPointsSelectionTool` with a linear kernel is used, which is not available
                on Windows.
            reducer: Optional GoldReductionTool instance for dimensionality reduction before selection.
            chunk: Optional chunk size for processing data in chunks.
            collate_fn: Optional collate function for the DataLoader.
                If None, `collate_keeping_sequences_as_sequences` is used.
            vectorized_key: Key pointing to the vector for selection. Defaults to "vectorized".
            include_vectorized_in_table: Whether to include the vectorized data in the selection table. Defaults to False.
            When an existing selection table was created without it, the vectors of the rows already in the
            table are read from the source table and filled in, keeping their selection and metadata.
                It is only applied if the selection table is created from a Table (it is forced anyway for Dataset).
            selection_key: Key for storing selection values. Defaults to "selected".
            label_key: Optional key for label stratification.
            exclude_labels: Optional set of label strings to exclude from selection. Default is None.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Minimum number of rows to accumulate before inserting into PixelTable. Default is 100.
            batch_size: Batch size used when iterating over the data.
            num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
            allow_existing: Whether to allow using an existing table. Defaults to True.
            distribute: Whether to use distributed selection. Not implemented yet. Defaults to False.
            drop_table: Whether to drop the table after dataset creation. Defaults to False.
            max_batches: Optional maximum number of batches to process.
            random_state: Optional random state for reproducibility during chunk assignment. Default is None.

        Raises:
            RuntimeError: If `selection_tool` is None on Windows, where the default
                `GoldGreedyKernelPointsSelectionTool` is not available.
            ValueError: If `exclude_labels` is provided but `label_key` is None.
            NotImplementedError: If `distribute` is True.
            ValueError: If a customizable key uses `idx` or `idx_vector`, collides
                with an identity column, or shares its value with another key, or
                if `to_keep_schema` uses one of those columns (see `GoldDoerWithTable`).
        """
        if selection_tool is None:
            if not _coreax_is_available():
                raise RuntimeError(
                    "GoldSelector needs an explicit selection_tool on Windows: the default "
                    "GoldGreedyKernelPointsSelectionTool relies on Coreax, which is not installed there."
                )
            selection_tool = GoldGreedyKernelPointsSelectionTool(
                feature_kernel=LinearKernel(output_scale=1, constant=0)
            )
        self.selection_tool = selection_tool
        self.reducer = reducer
        self.chunk = chunk
        self.vectorized_key = vectorized_key
        self.include_vectorized_in_table = include_vectorized_in_table
        self.selection_key = selection_key
        if exclude_labels is not None and label_key is None:
            raise ValueError(
                "If exclude_labels is provided, label_key must also be provided."
            )
        self.exclude_labels = exclude_labels
        if distribute:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldSelector."
            )
        self._distribute = distribute
        self.random_state = random_state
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
                "Distributed processing is not implemented for GoldSelector."
            )
        self._distribute = value

    def setup_selection_table(self, select_from: Dataset | Table) -> Table:
        """Set up the selection table based on the source dataset or table.

        Args:
            select_from: Dataset or Table to select from. If a Dataset is provided, each item should be a
                dictionary with at least the `vectorized_key` and `idx` keys after applying the collate_fn.
                If a Table is provided, it should contain at least the `vectorized_key`,
                `idx` and `idx_vector` columns.

        Returns: A PixelTable Table with the appropriate schema for selection,
            populated with rows corresponding to the source dataset or table.

        Raises:
            ValueError: If `allow_existing` is False and the table at `table_path` already exists, or
                if an existing selection table is missing the expected primary key `idx_vector`.
        """
        logger.info(f"Loading the existing selection table from {self.table_path}")
        try:
            old_selection_table = pxt.get_table(
                self.table_path,
                if_not_exists="ignore",
            )
        except Error:
            logger.info(f"No existing selection table from {self.table_path}")
            old_selection_table = None

        # selection table is expected to have a primary key allowing to idempotent updates
        if old_selection_table is not None:
            check_pxt_table_has_primary_key(old_selection_table, {"idx_vector"})

        if not self.allow_existing and old_selection_table is not None:
            raise ValueError(
                f"Table at path {self.table_path} already exists while "
                "allow_existing is False."
            )

        if isinstance(select_from, Table):
            selection_table = self._selection_table_from_table(
                select_from=select_from,
                old_selection_table=old_selection_table,
            )
        else:
            selection_table = self._selection_table_from_dataset(
                select_from, old_selection_table
            )

        return selection_table

    def select_in_dataset(
        self,
        select_from: Dataset | Table,
        select_size: int | float,
        value: str,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> GoldPxtTorchDataset:
        """Select a subset of samples using coresubset selection and return results as a GoldPxtTorchDataset.

        The selection process applies a coresubset selection algorithm on already vectorized
        representations of the data points and stores results in a PixelTable table specified by `table_path`.
        When the chunk attribute is set, the selection is performed in chunks to reduce memory consumption.
        If a reducer is provided, the vectors are reduced in dimension before applying the coresubset selection.

        This is a convenience wrapper that runs `select_in_table` to populate
        (or resume populating) the PixelTable table, then wraps the table into a
        `GoldPxtTorchDataset` for downstream consumption. If `drop_table` is True,
        the table will be removed after the dataset is created.

        Args:
            select_from: Dataset or Table to select from. If a Dataset is provided, each item should be a
                dictionary with at least the `vectorized_key` and `idx` keys after applying the collate_fn.
                If a Table is provided, it should contain at least the `vectorized_key`, `idx` and `idx_vector` columns.
            select_size: Number or ratio (between 0 and 1) of data points to select
            value: Value to set in the `selection_key` column for selected samples.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            A GoldPxtTorchDataset containing at least the selection information in the `selection_key` key
                and `idx` (index of the sample) and `idx_vector` (index of the vector) keys as well.
        """

        selected_table = self.select_in_table(
            select_from=select_from,
            select_size=select_size,
            value=value,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )

        selected_dataset = GoldPxtTorchDataset(selected_table, keep_cache=True)

        if self.drop_table:
            pxt.drop_table(selected_table)

        return selected_dataset

    def select_in_table(
        self,
        select_from: Dataset | Table,
        select_size: int | float,
        value: str,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Table:
        """Select a subset of samples using coresubset selection and store results in a PixelTable table.

        The selection process applies a coresubset selection algorithm on already vectorized
        representations of the data points and stores results in a PixelTable table specified by `table_path`.
        When the chunk attribute is set, the selection is performed in chunks to reduce memory consumption.
        If a reducer is provided, the vectors are reduced in dimension before applying the coresubset selection.

        This method is idempotent (i.e., failure proof), meaning that if it is called
        multiple times on the same dataset or table, it will restart the selection process
        based on the vectors already present in the PixelTable table.

        Args:
            select_from: Dataset or Table to select from. If a Dataset is provided, each item should be a
                dictionary with at least the `vectorized_key` and `idx` keys after applying the collate_fn.
                If a Table is provided, it should contain at least the `vectorized_key`, `idx` and `idx_vector` columns.
            select_size: Positive integer count or floating ratio in `(0, 1]` of
                data points to select. Booleans are not accepted.
            value: Value to set in the `selection_key` column for selected samples.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            A PixelTable Table containing at least the selection information in the `selection_key` column
                and `idx` (index of the sample) and `idx_vector` (index of the vector) columns as well.

        Raises:
            TypeError: If `value` is not a non-null string.
            ValueError: If `restriction_idx_key` is not `"idx"` or `"idx_vector"`,
                or `select_size` is neither a positive integer nor a float in `(0, 1]`.
        """
        if not isinstance(value, str):
            raise TypeError(
                f"value must be a non-null string, got {type(value).__name__}."
            )

        if restriction_idx_key not in ("idx", "idx_vector"):
            raise ValueError(
                "restriction_idx_key must be either 'idx' or 'idx_vector'."
            )

        if isinstance(select_size, float):
            if not (0.0 < select_size <= 1.0):
                raise ValueError(
                    "When select_size is a float, it must be in the range ]0.0, 1.0]."
                )
        else:
            validate_scalar(
                select_size,
                "select_size",
                kind="integer",
                require_nonnegative=True,
                allow_zero=False,
            )

        selection_table = self.setup_selection_table(select_from)
        if isinstance(select_from, Dataset):
            select_from = selection_table

        assert isinstance(select_from, Table)

        # define the number of element to sample
        total_query = (
            selection_table
            if restrict_to is None
            else selection_table.where(
                get_expr_from_column_name(selection_table, restriction_idx_key).isin(
                    restrict_to
                )
            )
        )
        total_size = total_query.select(selection_table.idx).distinct().count()
        if total_size == 0:
            raise ValueError("The selection table is empty.")
        if isinstance(select_size, int) and select_size > total_size:
            raise ValueError(
                f"select_size {select_size} cannot be greater than the total number of samples {total_size}."
            )

        select_count = (
            select_size
            if isinstance(select_size, int)
            else math.ceil(select_size * total_size)  # at least one sample
        )

        select_ratio = (
            select_size if isinstance(select_size, float) else select_count / total_size
        )

        selection_indices = self.get_selection_indices(
            selection_table,
            value,
            self.selection_key,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )
        already_selected_count = len(selection_indices)
        if already_selected_count > 0:
            # if new vectors have been added to the selection table
            # make sure already selected samples are already flagged out
            set_value_to_idx_rows(
                table=selection_table,
                col_expr=get_expr_from_column_name(selection_table, self.selection_key),
                idx_expr=selection_table.idx,
                indices=selection_indices,
                value=value,
            )

        still_to_select_count = select_count - already_selected_count
        if still_to_select_count == 0:
            logger.info(
                f"Selection table already fully filled out for {value} from {self.table_path}"
            )
            return selection_table
        elif still_to_select_count < 0:
            raise ValueError(
                f"Selection table already contains {already_selected_count} selected samples for {value}, "
                f"which is more than the requested {select_count} samples."
            )
        elif self.distribute:
            self._distributed_select(
                select_from=select_from,
                selection_table=selection_table,
                select_count=select_count,
                select_ratio=select_ratio,
                value=value,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
        else:
            self._sequential_select(
                select_from=select_from,
                selection_table=selection_table,
                select_count=select_count,
                select_ratio=select_ratio,
                value=value,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )

        selected_count = len(
            self.get_selection_indices(selection_table, value, self.selection_key)
        )
        logger.info(
            f"Selection table populated {selected_count} rows with value {value} at {self.table_path}"
        )

        return selection_table

    def _selection_table_from_table(
        self, select_from: Table, old_selection_table: Table | None
    ) -> Table:
        """Create or validate the selection table schema from a PixelTable table.

        This private method sets up the table structure with necessary columns for tracking
        selection status and ensures all rows from the source table are represented.

        Args:
            select_from: The source PixelTable table to select from.
            old_selection_table: Existing selection table if resuming, or None.

        Returns:
            The selection table with proper schema and initial rows.

        Raises:
            ValueError: If the source table does not contain the required `vectorized_key` column,
                or if the source table is empty when trying to infer the vectorized data schema.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()

        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        if self.label_key is not None:
            minimal_schema[self.label_key] = pxt.String

        selection_table = get_valid_table(
            table=old_selection_table
            if old_selection_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )

        if self.vectorized_key not in select_from.columns():
            raise ValueError(
                f"Table at path {self.table_path} does not contain "
                f"the required column {self.vectorized_key}."
            )

        selection_table_cols = selection_table.columns()
        if self.selection_key not in selection_table_cols:
            selection_table.add_column(
                if_exists="error", **{self.selection_key: pxt.String}
            )

        if (
            self.include_vectorized_in_table
            and self.vectorized_key not in selection_table_cols
        ):
            idx_vectors = [row["idx_vector"] for row in select_from.sample(1).collect()]
            if not idx_vectors:
                raise ValueError(
                    f"Source table at {self.table_path} is empty, cannot sample vectorized data for schema inference."
                )
            sample = get_sample_row_from_idx(
                select_from,
                idx_key="idx_vector",
                # make sure to take an existing vector
                idx=idx_vectors[0],
                collate_fn=self.collate_fn,
                expected_keys=[self.vectorized_key],
            )

            vectorized_value = sample[self.vectorized_key].squeeze(0)
            selection_table.add_column(
                **{
                    self.vectorized_key: pxt.Array[  # type: ignore[misc]
                        vectorized_value.shape, pxt.Float
                    ]
                }
            )

        if self.include_vectorized_in_table:
            missing_idx = set(self._missing_vectorized_idx(selection_table))
            if missing_idx:
                source_idx = get_expr_from_column_name(select_from, "idx_vector")
                missing_view = select_from.where(source_idx.isin(missing_idx)).select(
                    source_idx,
                    get_expr_from_column_name(select_from, self.vectorized_key),
                )
                self._fill_vectorized_column_from_dataset(
                    GoldPxtTorchDataset(missing_view, keep_cache=False), selection_table
                )

        if selection_table.count() > 0:
            to_select_indices = set(
                [
                    row["idx_vector"]
                    for row in select_from.select(select_from.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            already_in_selection = set(
                [
                    row["idx_vector"]
                    for row in selection_table.select(selection_table.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            still_to_select = to_select_indices.difference(already_in_selection)
            if not still_to_select:
                logger.info(
                    f"The selection table is already initialized in {self.table_path}"
                )
                return selection_table

        col_list = ["idx", self.vectorized_key]
        if self.to_keep_schema is not None:
            col_list.extend(list(self.to_keep_schema.keys()))

        if self.selection_key in select_from.columns():
            col_list.append(self.selection_key)

        if self.label_key is not None and self.label_key in select_from.columns():
            col_list.append(self.label_key)

        self._add_rows_to_selection_table_from_dataset(
            select_from=GoldPxtTorchDataset(
                select_from.select(
                    *[
                        get_expr_from_column_name(select_from, col)
                        for col in col_list + ["idx_vector"]
                    ]
                ),
                keep_cache=False,
            ),
            selection_table=selection_table,
            include_vectorized=self.include_vectorized_in_table,
        )

        return selection_table

    def _selection_table_from_dataset(
        self, select_from: Dataset, old_selection_table: Table | None
    ) -> Table:
        """Create or validate the selection table schema from a PyTorch Dataset.

        This private method sets up the table structure with necessary columns
        and validate that the vectorized column is present in the dataset.

        Args:
            select_from: The source PyTorch Dataset to select from.
            old_selection_table: Existing selection table if resuming, or None.

        Returns:
            The selection table with proper schema.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()
        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        if self.label_key is not None:
            minimal_schema[self.label_key] = pxt.String

        selection_table = get_valid_table(
            table=old_selection_table
            if old_selection_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )
        selection_table_cols = selection_table.columns()
        if self.vectorized_key not in selection_table_cols:
            sample = get_dataset_sample_dict(
                select_from,
                collate_fn=self.collate_fn,
                expected=[self.vectorized_key],
            )

            vectorized_value = (
                sample[self.vectorized_key].squeeze(0).detach().cpu().numpy()
            )
            selection_table.add_column(
                **{
                    self.vectorized_key: pxt.Array[  # type: ignore[misc]
                        vectorized_value.shape, pxt.Float
                    ]
                }
            )

        if self.selection_key not in selection_table_cols:
            selection_table.add_column(
                if_exists="error", **{self.selection_key: pxt.String}
            )

        if self.include_vectorized_in_table:
            # rows created before the column existed, or left empty by an interrupted run, get
            # their vectors from the dataset: the dataset is read once more for them
            self._fill_vectorized_column_from_dataset(select_from, selection_table)

        self._add_rows_to_selection_table_from_dataset(
            select_from, selection_table, include_vectorized=True
        )

        return selection_table

    def _fill_vectorized_column_from_dataset(
        self, vectors_dataset: Dataset, selection_table: Table
    ) -> None:
        """Fill missing vectors in the selection table.

        The dataset is read in batches with the configured `collate_fn`.
        Raise `ValueError` if a row to fill has no matching source sample.
        """
        missing_idx = set(self._missing_vectorized_idx(selection_table))
        if not missing_idx:
            return

        dataloader = DataLoader(
            vectors_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        filled: set[int] = set()
        for batch_idx, batch in tqdm(
            enumerate(dataloader),
            desc="Filling the vectors of the selection table",
            total=(len(dataloader) if hasattr(vectors_dataset, "__len__") else None),
        ):
            if "idx_vector" not in batch:
                # a dataset sample may carry no index; the insertion path derives it from
                # the batch position, so the fill uses the same positional indices
                starts = batch_idx * self.batch_size
                batch["idx_vector"] = [
                    starts + idx for idx in range(len(batch[self.vectorized_key]))
                ]

            batch_rows: list[dict[str, Any]] = []
            for position, idx_value in enumerate(batch["idx_vector"]):
                idx_vector = (
                    int(idx_value.item())
                    if isinstance(idx_value, torch.Tensor)
                    else int(idx_value)
                )
                if idx_vector not in missing_idx:
                    continue

                vectorized_value = batch[self.vectorized_key][position]
                vectorized_value = (
                    vectorized_value.detach().cpu().numpy()
                    if isinstance(vectorized_value, torch.Tensor)
                    else np.asarray(vectorized_value)
                )
                batch_rows.append(
                    {
                        "idx_vector": idx_vector,
                        self.vectorized_key: vectorized_value,
                    }
                )
                filled.add(idx_vector)

            if batch_rows:
                selection_table.batch_update(batch_rows)

        not_in_source = sorted(missing_idx - filled)
        if not_in_source:
            raise ValueError(
                f"{len(not_in_source)} rows of the selection table in {self.table_path} have no "
                f"sample in the source, so their {self.vectorized_key} cannot be filled: "
                f"{not_in_source[:10]}"
            )

    def _missing_vectorized_idx(self, selection_table: Table) -> list[int]:
        """Return the `idx_vector` values whose vector is still empty in the selection table."""
        vector_col = get_expr_from_column_name(selection_table, self.vectorized_key)
        return [
            row["idx_vector"]
            for row in selection_table.where(vector_col == None)  # noqa: E711
            .select(selection_table.idx_vector)
            .collect()
        ]

    def _add_rows_to_selection_table_from_dataset(
        self,
        select_from: Dataset,
        selection_table: Table,
        include_vectorized: bool = False,
    ) -> None:
        """Add rows from the source dataset to the selection table.

        This private method iterates through the dataset in batches and populates the
        selection table with vectorized data and metadata, skipping already processed samples.

        Args:
            select_from: The source PyTorch Dataset.
            selection_table: The selection table to populate.
            include_vectorized: Whether to include the vectorized data in the selection table.
        """
        dataloader = DataLoader(
            select_from,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        # the vectors already present in the selection table will be excluded
        # from the batches to process to avoid duplicates and speed up processing
        # as well as the ones with excluded labels if specified
        to_exclude_from_batch = set(
            [
                row["idx_vector"]
                for row in selection_table.select(selection_table.idx_vector).collect()
            ]
        )

        ready_to_insert: list[dict[str, Any]] = []

        for batch_idx, batch in tqdm(
            enumerate(dataloader),
            desc="Initializing rows for the selection table",
            total=(
                None if hasattr(select_from, "__len__") is False else len(dataloader)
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

            if self.exclude_labels is not None and self.label_key in batch:
                assert self.label_key is not None
                to_exclude_from_batch.update(
                    get_indices_with_labels(
                        batch,
                        self.label_key,
                        self.exclude_labels,
                        index_key="idx_vector",
                    )
                )

            # Remove the vectors already present in the selection table to avoid duplicates and speed up processing
            # and as well the ones with excluded labels
            if to_exclude_from_batch:
                batch = filter_batch_from_indices(
                    batch,
                    to_exclude_from_batch,
                    index_key="idx_vector",
                )

                if len(batch) == 0:
                    continue  # all samples already described

            if self.selection_key not in batch:
                batch[self.selection_key] = [
                    None for _ in range(len(batch[self.vectorized_key]))
                ]

            # add newly added vectors to the exclusion set to avoid duplicates in the next batches
            to_exclude_from_batch.update(
                [
                    idx.item() if isinstance(idx, torch.Tensor) else idx
                    for idx in batch["idx_vector"]
                ]
            )
            to_insert_keys = ["idx", self.selection_key]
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
                selection_table.insert(ready_to_insert)
                ready_to_insert = []

        if ready_to_insert:
            selection_table.insert(ready_to_insert)

    @staticmethod
    def get_selection_pxt_query(
        table: Table,
        value: str | None,
        selection_key: str,
        label_key: str | None = None,
        label_value: str | None = None,
        idx_key: str = "idx",
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Query:
        """Get the Pixeltable query to access samples selected with a given value.

        Args:
            table: PixelTable table to query.
            value: Value in the selection_key column to filter selected samples.
            selection_key: Column name used to store selection values.
            label_key: Optional column name used to filter samples by label.
            label_value: Optional label value to filter samples by label.
            idx_key: Column name used to get sample indices.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            A PixelTable Query object that can be executed to access
                the samples with the specified value (and label if specified).

        Raises:
            ValueError: If only one of `label_key` or `label_value` is provided (both must be set together).
        """
        idx_col = get_expr_from_column_name(table, idx_key)
        selection_col = get_expr_from_column_name(table, selection_key)
        if label_value is not None and label_key is not None:
            label_col = get_expr_from_column_name(table, label_key)
            query = (selection_col == value) & (label_col == label_value)  # noqa: E712
        else:
            if label_key is not None or label_value is not None:
                raise ValueError("label_key and label_value must be set together.")
            query = selection_col == value  # noqa: E712

        if restrict_to is not None:
            restrict_idx_col = get_expr_from_column_name(table, restriction_idx_key)
            query = query & restrict_idx_col.isin(restrict_to)

        return table.where(query).select(idx_col).distinct()

    @staticmethod
    def get_selection_indices(
        table: Table,
        value: str | None,
        selection_key: str = "selected",
        label_key: str | None = None,
        label_value: str | None = None,
        idx_key: str = "idx",
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> set[int]:
        """Get the indices of samples selected with a given value.

        Args:
            table: PixelTable table to query.
            value: Value in the selection_key column to filter selected samples.
            selection_key: Column name used to store selection values.
            label_key: Optional column name used to filter samples by label.
            label_value: Optional label value to filter samples by label.
            idx_key: Column name used to get sample indices.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            A set of indices with the specified value (and label if specified).

        Raises:
            ValueError: If only one of `label_key` or `label_value` is provided (both must be set together).
        """
        return set(
            [
                row[idx_key]
                for row in GoldSelector.get_selection_pxt_query(
                    table=table,
                    value=value,
                    selection_key=selection_key,
                    label_key=label_key,
                    label_value=label_value,
                    idx_key=idx_key,
                    restrict_to=restrict_to,
                    restriction_idx_key=restriction_idx_key,
                ).collect()
            ]
        )

    @staticmethod
    def get_selection_count(
        table: Table,
        value: str | None,
        selection_key: str,
        label_key: str | None = None,
        label_value: str | None = None,
        idx_key: str = "idx",
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> int:
        """Get the number of samples selected with a given value.

        Args:
            table: PixelTable table to query.
            value: Value in the selection_key column to filter selected samples.
            selection_key: Column name used to store selection values.
            label_key: Optional column name used to filter samples by label.
            label_value: Optional label value to filter samples by label.
            idx_key: Column name used to get sample indices.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Returns:
            The number of samples with the specified value (and label if specified).
        """
        return GoldSelector.get_selection_pxt_query(
            table=table,
            value=value,
            selection_key=selection_key,
            label_key=label_key,
            label_value=label_value,
            idx_key=idx_key,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        ).count()

    def _sequential_select(
        self,
        select_from: Table,
        selection_table: Table,
        select_count: int,
        select_ratio: float,
        value: str | None,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Run sequential (single-process) selection process.

        This private method handles label-stratified selection if a label_key is configured,
        otherwise performs selection on the full dataset. It delegates the actual coresubset
        selection to _label_select.

        Args:
            select_from: The source table with vectorized data.
            selection_table: The table to store selection results.
            select_count: Number of samples to select.
            select_ratio: Ratio of samples to select (between 0 and 1).
            value: Value to assign to selected samples in the selection_key column.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Raises:
            ValueError: If not enough samples are available for a label when `force_all_labels` is True.
        """
        if self.label_key is not None:
            label_col = get_expr_from_column_name(selection_table, self.label_key)

            already_selected_count = self.get_selection_count(
                table=selection_table,
                value=value,
                selection_key=self.selection_key,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
            logger.info(
                f"The selection value '{value}' has already {already_selected_count} samples"
            )

            # The selection is done iteratively per label
            # The first labels might as well include the next labels in case of multi labels per sample
            # For the first selection loop, the initial target count is limiting the selection
            # (allowing to maximize the idempotence), but if not enough samples have been selected,
            # a new round of selection is done allowing some labels to not be sampled
            # (the selection count ends up to 0 for the label) and the selection
            # is going on ignoring the count selected in the previous round.
            force_all_labels = True
            labels = sorted(
                set(
                    row[self.label_key]
                    for row in selection_table.select(label_col).distinct().collect()
                )
            )
            while already_selected_count < select_count:
                # For the first loop, the initial count is the target and all labels are forced to be selected.
                # For the next loops, only the missing count is targeted
                loop_select_count = (
                    select_count  # force_all_labels means 1st initial selection loop
                    if force_all_labels
                    else select_count
                    - already_selected_count  # otherwise, select only the remaining samples to select after counting the already selected ones for the label
                )
                logger.info(
                    f"Selection loop per label with target count {loop_select_count} for value '{value}'"
                )
                # During the loop over the labels, the status of each label is computed and this values
                # allows to define how many samples are still to select for the label
                # For the first loop, the initial population is considered as null in order to maximize the idempotence.
                # For the next loops, the already selected samples are the basis for the selection
                label_counts_init = (
                    {label: 0 for label in labels}
                    if force_all_labels
                    else {
                        label: self.get_selection_count(
                            selection_table,
                            value,
                            self.selection_key,
                            self.label_key,
                            label,
                            restrict_to=restrict_to,
                            restriction_idx_key=restriction_idx_key,
                        )
                        for label in labels
                    }
                )

                selection_label_counts = (
                    self._compute_label_counts_for_selection_from_selection_ratio(
                        selection_table=selection_table,
                        labels=labels,
                        select_ratio=select_ratio,
                        value=value,
                        restrict_to=restrict_to,
                        restriction_idx_key=restriction_idx_key,
                    )
                    if force_all_labels
                    else self._compute_label_counts_from_not_selected_ratios(
                        selection_table=selection_table,
                        labels=labels,
                        select_count=loop_select_count,
                        restrict_to=restrict_to,
                        restriction_idx_key=restriction_idx_key,
                    )
                )
                # start with the labels with the lowest population in order to maximize the
                # representativeness of the selection for all labels in multilabel tasks
                selection_label_counts = dict(
                    sorted(selection_label_counts.items(), key=lambda item: item[1])
                )
                for label_value, label_count in selection_label_counts.items():
                    if label_count == 0:
                        if force_all_labels:
                            raise ValueError(
                                f"Not enough sample for Label '{label_value}' to run the selection"
                            )

                        continue

                    # if the label is already selected for at least the target count defined for the label,
                    # skip the label (over selection is not an issue)
                    label_count_status = (
                        self.get_selection_count(
                            table=selection_table,
                            value=value,
                            selection_key=self.selection_key,
                            label_key=self.label_key,
                            label_value=label_value,
                            restrict_to=restrict_to,
                            restriction_idx_key=restriction_idx_key,
                        )
                        - label_counts_init[label_value]
                    )
                    if label_count_status >= label_count:
                        logger.info(
                            f"Label '{label_value}' has already enough selected samples "
                            f"for value '{value}' with {label_count_status} samples already selected, "
                            f"skipping the label"
                        )
                        continue

                    # select the missing ones based on the current status of the label
                    # in order to reach the target count for the label
                    logger.info(
                        f"Selecting {label_count} samples for label '{label_value}' for value '{value}'"
                    )
                    self._select_label(
                        select_from=select_from,
                        selection_table=selection_table,
                        select_count=(
                            label_count
                            if force_all_labels
                            else label_count - label_count_status
                        ),
                        value=value,
                        label_value=label_value,
                        from_already=force_all_labels,
                        restrict_to=restrict_to,
                        restriction_idx_key=restriction_idx_key,
                    )

                # after the first loop, labels with lower population might are allowed to be sampled again.
                force_all_labels = False
                already_selected_count = self.get_selection_count(
                    selection_table, value=value, selection_key=self.selection_key
                )

        else:
            logger.info(f"Selecting {select_count} samples for value '{value}'")
            self._select_label(
                select_from=select_from,
                selection_table=selection_table,
                select_count=select_count,
                value=value,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )

    def _select_label(
        self,
        select_from: Table,
        selection_table: Table,
        select_count: int,
        value: str | None,
        label_value: str | None = None,
        from_already: bool = True,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Perform coresubset selection for a specific label or all data.

        This private method implements chunked coresubset selection.
        It processes data in chunks to manage memory, applies optional dimensionality reduction,
        and updates the selection table with selected samples.

        Args:
            select_from: The source table with vectorized data.
            selection_table: The table to store selection results.
            select_count: Number of samples to select.
            value: Value to assign to selected samples in the selection_key column.
            label_value: Optional label value to filter samples by label.
            from_already: Whether to restart selection from the already selected ones for the label.
                If False, the selection is done to select the full select_count even if some samples have already
                been selected for the label. If True, the selection is done to select only the remaining samples
                to reach select_count when counting the already selected ones for the label.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Raises:
            ValueError: If `select_count` exceeds the number of available unique data points in the dataset.
            ValueError: If no more samples are available for selection but the selection is not complete.
        """
        selection_col = get_expr_from_column_name(selection_table, self.selection_key)
        vectorized_col = get_expr_from_column_name(select_from, self.vectorized_key)

        # define the number of samples to select from the already sampled ones for the label
        # when more_than_already is False, the selection is done to select only the remaining samples
        # to reach select_count. When it is True, the selection is done to select the full select_count
        # even if some samples have already been selected
        already_selected_count = self.get_selection_count(
            table=selection_table,
            value=value,
            selection_key=self.selection_key,
            label_key=self.label_key,
            label_value=label_value,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )

        # validate that there is still enough samples to select from
        current_selected_count = already_selected_count if from_already else 0
        available_samples_for_selection_count = self.get_selection_count(
            table=selection_table,
            value=None,
            selection_key=self.selection_key,
            label_key=self.label_key,
            label_value=label_value,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )
        still_to_select = select_count - current_selected_count
        if available_samples_for_selection_count < still_to_select:
            raise ValueError(
                f"Cannot select more unique data points ({still_to_select}) "
                f"than still available in the dataset ({available_samples_for_selection_count})."
            )

        # The coresubset selection is done from all the vectors (after filtering) of all data points
        # (depending on data, a data point can have multiple vectors).
        # Then, the same data point can be selected multiple times if it has multiple vectors selected.
        # To achieve select_count of unique data points, we loop until we have enough unique data points selected.
        available_query = selection_col == None  # noqa: E711
        selection_scope = f"value '{value}'"
        if label_value is not None:
            assert self.label_key is not None
            label_col = get_expr_from_column_name(selection_table, self.label_key)
            available_query = available_query & (label_col == label_value)  # noqa: E712 E711
            selection_scope += f" and label '{label_value}'"

        if restrict_to is not None:
            restricted_idx_col = get_expr_from_column_name(
                selection_table, restriction_idx_key
            )
            available_query = available_query & restricted_idx_col.isin(restrict_to)

        while current_selected_count < select_count:
            logger.info(
                f"Starting coresubset selection for {selection_scope}"
                f" with target count {select_count} and already selected count {already_selected_count}"
            )
            loop_start = (
                current_selected_count  # validate some samples have been selected
            )
            selection_pool = selection_table.where(available_query)

            # when the number of samples to select is the same as the number of samples available for selection,
            # the coresubset selection can be skipped and all the available samples are selected
            still_selectable = (
                selection_pool.select(selection_table.idx).distinct().count()
            )
            if still_selectable == 0:
                if from_already:
                    raise ValueError(
                        "No more sample available for selection, but the selection is not complete. "
                        "This might be due to an issue in the selection process or the data."
                    )

                break

            loop_select_count = select_count - current_selected_count
            if loop_select_count != select_count:
                logger.info(
                    f"{current_selected_count} samples have already been selected for {selection_scope}. "
                    f"Selecting the remaining {loop_select_count} samples to reach the target count {select_count}"
                )

            if loop_select_count == still_selectable:
                logger.info(
                    f"Selecting all the remaining {still_selectable} samples for "
                    f"{selection_scope} to reach the target count {select_count}"
                )
                set_value_to_idx_rows(
                    table=selection_table,
                    col_expr=selection_col,
                    idx_expr=selection_table.idx,
                    indices=set(
                        row["idx"]
                        for row in selection_pool.select(selection_table.idx)
                        .distinct()
                        .collect()
                    ),
                    value=value,
                )
                break

            # assign the vectors to chunks for chunked selection
            to_select_vector_indices = [
                row["idx_vector"]
                for row in selection_pool.select(selection_table.idx_vector).collect()
            ]
            chunk_assignment = get_random_chunk_assignment(
                to_chunk=to_select_vector_indices,
                max_chunk_size=self.chunk,
                random_state=self.random_state,
            )
            select_count_per_chunk = split_sampling_among_chunks(
                to_split=loop_select_count,
                chunk_sizes=[len(chunk) for chunk in chunk_assignment],
            )

            # make coresubset selection per chunk
            for chunk_indices, chunk_select_count in zip(
                chunk_assignment, select_count_per_chunk
            ):
                if chunk_select_count == 0:
                    continue

                logger.info(
                    f"Selecting {chunk_select_count} samples for {selection_scope} "
                    f"from a chunk of {len(chunk_indices)} vectors"
                )

                # update the vector available for selection because the selection from previous chunks
                # might have selected some of the samples in the current chunk, making them no longer
                # available for selection in the current chunk
                chunk_vector_indices_not_selected = [
                    row["idx_vector"]
                    for row in selection_table.where(
                        (selection_table.idx_vector.isin(chunk_indices))
                        & (selection_col == None)  # noqa: E711
                    )
                    .select(selection_table.idx_vector)
                    .collect()
                ]
                if len(chunk_vector_indices_not_selected) == 0:
                    logger.info(
                        f"No more vector available for selection in the current "
                        f"chunk for {selection_scope}, skipping the chunk"
                    )
                    continue

                # load the vectors and the corresponding indices for the chunk
                to_select_from = select_from.where(
                    select_from.idx_vector.isin(chunk_vector_indices_not_selected)
                ).select(select_from.idx, vectorized_col)
                to_select_for_chunk = [
                    (
                        torch.from_numpy(sample[self.vectorized_key]),
                        torch.tensor(sample["idx"]).unsqueeze(0),
                    )
                    for sample in to_select_from.collect()
                ]
                vectors_list, indices_list = map(list, zip(*to_select_for_chunk))
                vectors = torch.stack(vectors_list, dim=0)
                indices = torch.cat(indices_list, dim=0)

                if len(to_select_for_chunk) == chunk_select_count:
                    # take all the indices
                    # It can happen when the selection size is close to the total size
                    coresubset_indices = set(indices.tolist())
                else:
                    # The already selected vectors might influence the selection of the current chunk
                    anchors = None
                    already_selected_vector_indices = self.get_selection_indices(
                        selection_table,
                        value=value,
                        selection_key=self.selection_key,
                        label_key=self.label_key,
                        label_value=label_value,
                        idx_key="idx_vector",
                        restrict_to=restrict_to,
                        restriction_idx_key=restriction_idx_key,
                    )
                    if already_selected_vector_indices:
                        anchors_list = [
                            row[self.vectorized_key]
                            for row in select_from.where(
                                (
                                    select_from.idx_vector.isin(
                                        already_selected_vector_indices
                                    )
                                )
                            )
                            .select(vectorized_col)
                            .collect()
                        ]
                        anchors = torch.stack(
                            [torch.from_numpy(anchor) for anchor in anchors_list], dim=0
                        )

                    # make coresubset selection for the chunk
                    if self.reducer is not None:
                        to_be_reduced = (
                            vectors
                            if anchors is None
                            else torch.cat([anchors, vectors], dim=0)
                        )
                        reduced = (
                            self.reducer.fit_transform(to_be_reduced)
                            if isinstance(self.reducer, GoldReductionToolWithFit)
                            else self.reducer.transform(to_be_reduced)
                        )
                        if anchors is not None:
                            anchors, vectors = torch.split(
                                reduced, [len(anchors), len(vectors)], dim=0
                            )
                        else:
                            vectors = reduced

                    coresubset_indices = self._coresubset_selection(
                        vectors, chunk_select_count, indices, anchors
                    )

                # update table with selected indices
                set_value_to_idx_rows(
                    table=selection_table,
                    col_expr=selection_col,
                    idx_expr=selection_table.idx,
                    indices=coresubset_indices,
                    value=value,
                )

                current_selected_count = self.get_selection_count(
                    table=selection_table,
                    value=value,
                    selection_key=self.selection_key,
                    label_key=self.label_key,
                    label_value=label_value,
                    restrict_to=restrict_to,
                    restriction_idx_key=restriction_idx_key,
                )

                if not from_already:
                    current_selected_count -= already_selected_count  # remove the initial selection count to follow the current one

                logger.info(
                    f"Selected {current_selected_count} samples "
                    f"after the current chunk for {selection_scope}. "
                )

            logger.info(
                f"Selected {current_selected_count} samples in the current loop "
                f"for {selection_scope}."
            )

            if current_selected_count == loop_start:
                raise ValueError(
                    "No new samples were selected in the iteration, but the selection is not complete. "
                    "This might be due to an issue in the selection process or the data."
                )

    def _distributed_select(
        self,
        select_from: Table,
        selection_table: Table,
        select_count: int,
        select_ratio: float,
        value: str | None,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> None:
        """Run distributed selection process (not implemented).

        Args:
            select_from: The source table with vectorized data.
            selection_table: The table to store selection results.
            select_count: Number of samples to select.
            select_ratio: Ratio of samples to select.
            value: Value to assign to selected samples in the selection_key column.
            restrict_to: Optional set of indices to restrict the search to.
                If provided, only the selected indices in `restriction_idx_key` will be used for the selection.
            restriction_idx_key: Column name used to get sample indices for restriction.

        Raises:
            NotImplementedError: Always raised as distributed mode is not yet implemented.
        """
        raise NotImplementedError("Distributed selection is not implemented yet.")

    def _coresubset_selection(
        self,
        x: torch.Tensor,
        select_count: int,
        indices: torch.Tensor,
        anchors: torch.Tensor | None = None,
    ) -> set[int]:
        """Apply the selection algorithm.

        Args:
            x: Input vectors to select from.
            select_count: Number of vectors to select.
            indices: Original indices corresponding to each vector.
            anchors: Optional anchor vectors to influence the selection. Warning, depending on the selection tool,
            the anchors might not be of any use.

        Returns:
            Set of selected indices from the original index space.
        """
        selected_indices = self.selection_tool.select(x, select_count, anchors)

        return set(indices[torch.tensor(selected_indices)].tolist())

    def _compute_label_counts_from_not_selected_ratios(
        self,
        selection_table: Table,
        labels: list[str],
        select_count: int,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> dict[str, int]:
        # when all the labels have already been selected from the selection ratio
        # the missing samples are taken from remaining available ones
        # based on the ratios of the populations favorizing the most represented labels
        assert self.label_key is not None
        label_counts = {}
        for label in labels:
            count = self.get_selection_count(
                table=selection_table,
                value=None,
                selection_key=self.selection_key,
                label_key=self.label_key,
                label_value=label,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
            # only the remaining labels are kept
            if count > 0:
                label_counts[label] = count

        if not label_counts:
            raise RuntimeError(
                f"No more samples can be selected for any label. Cannot find {select_count} samples."
            )

        label_ratios = {
            value: ratio
            for value, ratio in zip(
                label_counts.keys(),
                get_ratios_for_counts(list(label_counts.values())),
            )
        }

        return get_sampling_count_from_ratios(
            label_ratios, select_count, force_non_zero=False
        )

    def _compute_label_counts_for_selection_from_selection_ratio(
        self,
        selection_table: Table,
        labels: list[str],
        select_ratio: float,
        value: str | None = None,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> dict[str, int]:
        # when selecting from the specified ratio, the label population include the available samples
        # but as well the samples already sampled with the selection value
        label_counts = {
            label: self.get_selection_count(
                table=selection_table,
                value=value,
                selection_key=self.selection_key,
                label_key=self.label_key,
                label_value=label,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
            + self.get_selection_count(
                table=selection_table,
                value=None,
                selection_key=self.selection_key,
                label_key=self.label_key,
                label_value=label,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )
            for label in labels
        }

        # The selection count for each label is first obtained from
        # flooring the multiplication of the label count by the selection ratio.
        # Then, labels with 0 selected samples are forced to have a non-zero
        # selection count by taking samples from the bigger labels.
        label_select_count = {
            label: math.floor(count * select_ratio)
            for label, count in label_counts.items()
        }

        return force_non_zero_count(label_select_count)
