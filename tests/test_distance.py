import torch
import pytest

from goldener.distance import (
    DistanceType,
    compute_cluster_centroids_and_intra_distances,
    compute_nearest_neighbor_distances,
    cosine_distance,
)


class TestCosineDistance:
    def test_basic_behavior(self) -> None:
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        d = cosine_distance(x, y)

        assert d.shape == (2, 2)

        assert torch.allclose(d[0, 0], torch.tensor(0.0))
        assert torch.allclose(d[1, 1], torch.tensor(0.0))

        assert torch.allclose(d[0, 1], torch.tensor(1.0))
        assert torch.allclose(d[1, 0], torch.tensor(1.0))

    def test_broadcasting_shapes(self) -> None:
        x = torch.randn(5, 8)
        y = torch.randn(3, 8)

        d = cosine_distance(x, y)

        assert d.shape == (5, 3)

    def test_zero_vectors_handling(self) -> None:
        x = torch.zeros(2, 4)
        y = torch.zeros(3, 4)

        d = cosine_distance(x, y)

        assert d.shape == (2, 3)
        assert torch.isfinite(d).all()

    def test_inputs_must_be_2d(self) -> None:
        x_1d = torch.tensor([1.0, 0.0])
        x_2d = torch.tensor([[1.0, 0.0]])

        with pytest.raises(ValueError, match="Input tensors must be 2D"):
            cosine_distance(x_1d, x_2d)

        with pytest.raises(ValueError, match="Input tensors must be 2D"):
            cosine_distance(x_2d, x_1d)

    def test_inputs_must_same_dim(self) -> None:
        x1 = torch.rand(2, 4)
        x2 = torch.rand(3, 5)

        with pytest.raises(ValueError, match="must have the same number of channels"):
            cosine_distance(x1, x2)


class TestDistanceType:
    def test_values(self) -> None:
        assert {metric.name: metric.value for metric in DistanceType} == {
            "EUCLIDEAN": "euclidean",
            "COSINE": "cosine",
        }

    @pytest.mark.parametrize(
        ("metric", "reference"),
        [(DistanceType.EUCLIDEAN, torch.cdist), (DistanceType.COSINE, cosine_distance)],
        ids=["euclidean", "cosine"],
    )
    def test_distance_function_matches_the_metric(self, metric, reference) -> None:
        generator = torch.Generator().manual_seed(0)
        queries = torch.randn(4, 3, generator=generator)
        references = torch.randn(6, 3, generator=generator)

        distances = metric.distance_function(queries, references)

        assert distances.shape == (4, 6)
        torch.testing.assert_close(distances, reference(queries, references))


class TestClusterDistanceHelpers:
    def test_compute_nearest_neighbor_distances(self) -> None:
        single = torch.tensor([[1.0, 2.0]])
        torch.testing.assert_close(
            compute_nearest_neighbor_distances(
                single, DistanceType.EUCLIDEAN.distance_function
            ),
            torch.tensor([0.0]),
        )

        points = torch.tensor([[0.0, 0.0], [1.0, 0.0], [10.0, 0.0]])
        nearest = compute_nearest_neighbor_distances(
            points, DistanceType.EUCLIDEAN.distance_function
        )
        torch.testing.assert_close(nearest, torch.tensor([1.0, 1.0, 9.0]))

    def test_compute_cluster_centroids_and_intra_distances(self) -> None:
        x = torch.tensor(
            [[0.0, 0.0], [10.0, 0.0], [14.0, 0.0]],
            dtype=torch.float32,
        )
        clusters = torch.tensor([0, 2, 2], dtype=torch.long)

        indices_list, centroids, dists_list, d_intra = (
            compute_cluster_centroids_and_intra_distances(
                x, clusters, DistanceType.EUCLIDEAN.distance_function
            )
        )

        assert [idx.tolist() for idx in indices_list] == [[0], [1, 2]]
        torch.testing.assert_close(centroids, torch.tensor([[0.0, 0.0], [12.0, 0.0]]))
        torch.testing.assert_close(dists_list[0], torch.tensor([0.0]))
        torch.testing.assert_close(dists_list[1], torch.tensor([2.0, 2.0]))
        torch.testing.assert_close(d_intra, torch.tensor([0.0, 2.0]))

    @pytest.mark.parametrize(
        ("x", "clusters", "error_match"),
        [
            pytest.param(
                torch.tensor([1.0, 2.0]),
                torch.tensor([0, 1], dtype=torch.long),
                "2D floating tensor",
                id="1D_x",
            ),
            pytest.param(
                torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.int32),
                torch.tensor([0], dtype=torch.long),
                "2D floating tensor",
                id="non_floating_x",
            ),
            pytest.param(
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
                torch.tensor([0, 1, 2], dtype=torch.long),
                "must contain one entry per row",
                id="mismatched_clusters_length",
            ),
        ],
    )
    def test_compute_cluster_centroids_and_intra_distances_invalid_inputs(
        self, x: torch.Tensor, clusters: torch.Tensor, error_match: str
    ) -> None:
        with pytest.raises(ValueError, match=error_match):
            compute_cluster_centroids_and_intra_distances(
                x, clusters, DistanceType.EUCLIDEAN.distance_function
            )
