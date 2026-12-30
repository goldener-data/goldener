"""Distance functions between vectors, shared by the selection and density weighing tools."""

from enum import Enum
from functools import partial
from typing import Callable

import torch
import torch.nn.functional as F
from typing_extensions import assert_never


from goldener.utils import validate_batched_tensor


def cosine_distance(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Computes cosine distance between each pair of the two collections of row vectors.

    Args:
        x1: A tensor of shape (n, d) representing n vectors of dimension d.
        x2: A tensor of shape (m, d) representing m vectors of dimension d.

    Returns:
        A tensor of shape (n, m) where the entry at (i, j) is the cosine distance between x1[i] and x2[j].

    Raises:
        ValueError: If `x1` or `x2` is not a 2D tensor.
        ValueError: If `x1` and `x2` do not have the same number of channels (feature dimension).
    """
    if x1.ndim != 2 or x2.ndim != 2:
        raise ValueError("Input tensors must be 2D")

    if x1.shape[1] != x2.shape[1]:
        raise ValueError("Input tensors must have the same number of channels")

    x_norm = F.normalize(x1, p=2, dim=-1)
    y_norm = F.normalize(x2, p=2, dim=-1)

    similarity = (x_norm @ y_norm.T).clamp(min=-1.0, max=1.0)

    return 1 - similarity


class DistanceType(Enum):
    """Supported pairwise distance metrics for tensor tools."""

    EUCLIDEAN = "euclidean"
    COSINE = "cosine"

    @property
    def distance_function(self) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Return the pairwise distance callable for this metric.

        Returns:
            A callable accepting tensors shaped `(num_queries, feature_dim)` and
            `(num_references, feature_dim)`, returning distances shaped
            `(num_queries, num_references)`. Euclidean distance uses `torch.cdist`
            without its matrix-multiplication shortcut; cosine distance uses
            `goldener.distance.cosine_distance`.
        """
        if self is DistanceType.EUCLIDEAN:
            return partial(
                torch.cdist,
                compute_mode="donot_use_mm_for_euclid_dist",
            )
        elif self is DistanceType.COSINE:
            return cosine_distance
        else:
            assert_never(self)


def compute_nearest_neighbor_distances(
    x: torch.Tensor,
    distance_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute the distance from each row vector to its nearest other row vector.

    Args:
        x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`.
        distance_func: Pairwise distance callable accepting two 2D tensors and
            returning a `(n, m)` distance matrix.

    Returns:
        A 1D tensor of shape `(num_vectors,)` containing the distance from each
        row to its closest other row, or `[0.0]` when `x` contains a single row.

    Raises:
        ValueError: If `x` is not a nonempty finite floating 2D tensor.
    """
    validate_batched_tensor(x, 2, None, "x", kind="floating")
    if len(x) == 1:
        return torch.zeros(1, device=x.device, dtype=x.dtype)

    pairwise_distances = distance_func(x, x)
    pairwise_distances.fill_diagonal_(float("inf"))
    return pairwise_distances.min(dim=1).values


def compute_cluster_centroids_and_intra_distances(
    x: torch.Tensor,
    clusters: torch.Tensor,
    distance_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> tuple[list[torch.Tensor], torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Compute per-cluster indices, centroids, point-to-centroid distances, and mean intra-cluster distances.

    Only cluster IDs present in `clusters` (sorted in ascending order) are returned;
    empty clusters are omitted. Singleton clusters receive a zero point-to-centroid
    distance and `0.0` intra-cluster distance.

    Args:
        x: Nonempty finite floating tensor shaped `(num_vectors, feature_dim)`.
        clusters: 1D integer tensor shaped `(num_vectors,)` with one cluster ID per row of `x`.
        distance_func: Pairwise distance callable accepting two 2D tensors and
            returning a `(n, m)` distance matrix.

    Returns:
        A tuple `(cluster_indices_list, centroids, dists_to_centroid_list, d_intra)`:
            - `cluster_indices_list`: List of 1D index tensors mapping each cluster's
              members back to row positions in `x`.
            - `centroids`: 2D tensor shaped `(num_nonempty_clusters, feature_dim)` of
              per-cluster mean vectors.
            - `dists_to_centroid_list`: List of 1D tensors giving each cluster member's
              distance to its cluster centroid.
            - `d_intra`: 1D tensor shaped `(num_nonempty_clusters,)` of mean intra-cluster
              distances.

    Raises:
        ValueError: If `x` is not a valid 2D floating tensor or `clusters` is not a
            matching 1D integer tensor.
    """
    validate_batched_tensor(x, 2, None, "x", kind="floating")
    validate_batched_tensor(clusters, 1, len(x), "clusters", kind="integer")

    clusters = clusters.to(device=x.device, dtype=torch.long)

    # Group the rows by cluster in one pass instead of scanning the full cluster
    # tensor once per cluster. The stable sort keeps the members of a cluster in
    # ascending row order, which is the order the per-cluster scan produced.
    row_order = torch.argsort(clusters, stable=True)
    counts = torch.unique_consecutive(clusters[row_order], return_counts=True)[1]

    cluster_indices_list: list[torch.Tensor] = []
    centroids_list: list[torch.Tensor] = []
    dists_to_centroid_list: list[torch.Tensor] = []
    d_intra_values: list[float] = []

    for cluster_indices in torch.split(row_order, counts.tolist()):
        cluster_x = x[cluster_indices]
        centroid = cluster_x.mean(dim=0)

        cluster_indices_list.append(cluster_indices)
        centroids_list.append(centroid)

        if len(cluster_indices) == 1:
            dists_to_centroid = torch.zeros(1, device=x.device, dtype=x.dtype)
            d_intra_values.append(0.0)
        else:
            dists_to_centroid = distance_func(cluster_x, centroid.unsqueeze(0)).squeeze(
                1
            )
            d_intra_values.append(float(dists_to_centroid.mean().item()))
        dists_to_centroid_list.append(dists_to_centroid)

    centroids = torch.stack(centroids_list, dim=0)
    d_intra = torch.tensor(d_intra_values, device=x.device, dtype=x.dtype)
    return cluster_indices_list, centroids, dists_to_centroid_list, d_intra
