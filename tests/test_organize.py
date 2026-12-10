from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import Dataset, Subset
import pixeltable as pxt

from goldener import (
    GoldDescriptor,
    GoldClusterizer,
    GoldClusterizedBatchSampler,
    GoldClusteringTool,
    GoldTorchEmbeddingToolConfig,
    GoldTorchEmbeddingTool,
    GoldDensityWeightsCurriculumBatchSampler,
    GoldDensityWeigher,
    GoldDensityWeighingTool,
    GoldKnnDensityWeighingTool,
)
from goldener.organize import (
    ExhaustedClusterStrategy,
    PacingFunction,
    get_indices_per_cluster_for_subset,
)
from goldener.torch_utils import collate_keeping_sequences_as_sequences
from goldener.vectorize import GoldVectorizer, GoldTensorVectorizationTool


class DummyDataset(Dataset):
    def __init__(self, samples):
        self._samples = samples

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return self._samples[idx]


class DummyModel(torch.nn.Module):
    def forward(self, x):
        return x


class ColumnDensityWeigher(GoldDensityWeighingTool):
    def weigh(self, x, sample_idx=None):
        return x[:, 0]

    def weigh_batch(self, x, batch, sample_idx=None, batch_sample_idx=None):
        return batch[:, 0]


@pytest.fixture
def pxt_unit_test_dir():
    pxt.drop_dir("unit_test", force=True)
    pxt.create_dir("unit_test", if_exists="ignore")
    yield
    pxt.drop_dir("unit_test", force=True)


@pytest.fixture(scope="function")
def descriptor():
    model = DummyModel()
    config = GoldTorchEmbeddingToolConfig(model=model, layers=None)
    return GoldDescriptor(
        table_path="unit_test.descriptor_batcher",
        embedder=GoldTorchEmbeddingTool(config),
        batch_size=2,
        collate_fn=None,
        device=torch.device("cpu"),
        allow_existing=False,
    )


@pytest.fixture(scope="function")
def vectorizer():
    return GoldVectorizer(
        table_path="unit_test.vectorizer_batcher",
        vectorizer=GoldTensorVectorizationTool(),
        collate_fn=collate_keeping_sequences_as_sequences,
        batch_size=2,
    )


@pytest.fixture(scope="function")
def clusterizer():
    return GoldClusterizer(
        table_path="unit_test.clusterizer_batcher",
        clustering_tool=DummySingleSizeClusteringTool(),
        allow_existing=False,
    )


class DummySingleSizeClusteringTool(GoldClusteringTool):
    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        cluster_assignment = []
        for assignment_idx in range(len(x) // n_clusters):
            cluster_assignment.extend(list(range(n_clusters)))

        return torch.tensor(cluster_assignment)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DummyMultiSizesClusteringTool(GoldClusteringTool):
    def __init__(self, remove: int) -> None:
        self.remove = remove

    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        cluster_assignment = []
        for assignment_idx in range((len(x) - self.remove) // n_clusters):
            cluster_assignment.extend(list(range(n_clusters)))

        cluster_assignment.extend([0] * self.remove)

        return torch.tensor(cluster_assignment)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class DummyEmptySizesClusteringTool(GoldClusteringTool):
    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        cluster_assignment = []
        for assignment_idx in range(len(x) // (n_clusters - 1)):
            cluster_assignment.extend(list(range(n_clusters - 1)))

        return torch.tensor(cluster_assignment)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def make_multi_size_batch_sampler(
    generator: torch.Generator | None,
    strategy: ExhaustedClusterStrategy = ExhaustedClusterStrategy.RESTART,
) -> GoldClusterizedBatchSampler:
    dataset = DummyDataset(
        [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
    )
    clusterizer = GoldClusterizer(
        table_path="unit_test.clusterizer_batcher",
        clustering_tool=DummyMultiSizesClusteringTool(5),
        allow_existing=False,
    )
    return GoldClusterizedBatchSampler(
        dataset=dataset,
        batch_size=3,
        clusterizer=clusterizer,
        n_clusters=5,
        generator=generator,
        strategy=strategy,
    )


def get_sampling_details_from_epochs(
    epochs: list[list[list[int]]],
) -> dict[str, list[int]]:
    return {
        "steps_per_epoch": [len(epoch) for epoch in epochs],
        "samples_per_step": [len(batch) for epoch in epochs for batch in epoch],
    }


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestGoldClusterizedBatchSampler:
    def test_simple_usage(self, clusterizer):
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=None,
            vectorizer=None,
            force_same_size=True,
            shuffle=False,
            generator=None,
        )
        not_shuffled_batches = [batch for batch in batch_sampler]
        assert len(not_shuffled_batches) == 4
        for batch in not_shuffled_batches:
            assert len(batch) == 5

        not_shuffled_indices = [idx for batch in not_shuffled_batches for idx in batch]
        assert not_shuffled_indices == list(range(20))

        batch_sampler.shuffle = True
        shuffled_indices = [idx for batch in batch_sampler for idx in batch]
        assert sorted(not_shuffled_indices) == sorted(shuffled_indices)
        assert shuffled_indices != not_shuffled_indices

        shuffled_again_indices = [idx for batch in batch_sampler for idx in batch]
        assert shuffled_indices != shuffled_again_indices

    def test_multi_size_cluster(self):
        table_path = "unit_test.clusterizer_batcher"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        clusterizer = GoldClusterizer(
            table_path=table_path,
            clustering_tool=DummyMultiSizesClusteringTool(5),
            allow_existing=False,
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=None,
            vectorizer=None,
            force_same_size=False,
            shuffle=False,
            generator=None,
        )
        not_shuffled_batches = [batch for batch in batch_sampler]
        assert len(not_shuffled_batches) == 8
        for batch in not_shuffled_batches:
            assert len(batch) == 5

        not_shuffled_indices = [idx for batch in not_shuffled_batches for idx in batch]
        assert not_shuffled_indices != list(range(20))

        batch_sampler.shuffle = True
        shuffled_indices = [idx for batch in batch_sampler for idx in batch]
        assert shuffled_indices != not_shuffled_indices

        shuffled_again_indices = [idx for batch in batch_sampler for idx in batch]
        assert shuffled_indices != shuffled_again_indices

    def test_with_descriptor_and_vectorizer(self, descriptor, vectorizer, clusterizer):
        dataset = DummyDataset(
            [
                {
                    "data": torch.rand(
                        4,
                        1,
                    ),
                    "idx": idx,
                }
                for idx in range(20)
            ]
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=descriptor,
            vectorizer=vectorizer,
            force_same_size=True,
            shuffle=False,
            generator=None,
        )
        not_shuffled_batches = [batch for batch in batch_sampler]
        assert len(not_shuffled_batches) == 4
        for batch in not_shuffled_batches:
            assert len(batch) == 5

        not_shuffled_indices = [idx for batch in not_shuffled_batches for idx in batch]
        assert not_shuffled_indices == list(range(20))

    def test_force_set_size_failure(self):
        table_path = "unit_test.clusterizer_batcher"
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        clusterizer = GoldClusterizer(
            table_path=table_path,
            clustering_tool=DummyMultiSizesClusteringTool(5),
            allow_existing=False,
        )
        with pytest.raises(
            ValueError, match="All the clusters are required to have the same size"
        ):
            GoldClusterizedBatchSampler(
                dataset=dataset,
                clusterizer=clusterizer,
                batch_size=5,
                descriptor=None,
                vectorizer=None,
                force_same_size=True,
                shuffle=False,
                generator=None,
            )

    def test_with_generator(self, clusterizer):
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        clusterizer.allow_existing = True
        generator = torch.Generator().manual_seed(42)
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=None,
            vectorizer=None,
            force_same_size=True,
            shuffle=True,
            generator=generator,
        )
        shuffled_batches_1 = [batch for batch in batch_sampler]

        generator = torch.Generator().manual_seed(42)
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=None,
            vectorizer=None,
            force_same_size=True,
            shuffle=True,
            generator=generator,
        )
        shuffled_batches_2 = [batch for batch in batch_sampler]

        assert shuffled_batches_1 == shuffled_batches_2

    def test_with_subset(self, clusterizer):
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        subset = Subset(dataset, [0, 4, 9, 14, 19])
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=subset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=None,
            vectorizer=None,
            force_same_size=True,
            shuffle=False,
            generator=None,
        )
        batches = [batch for batch in batch_sampler]
        assert len(batches) == 1
        for batch in batches:
            assert len(batch) == 5

        batcher_indices = [idx for batch in batches for idx in batch]
        assert batcher_indices == list(range(5))

    def test_n_clusters_above_batch_size(self):
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        clusterizer = GoldClusterizer(
            table_path="unit_test.clusterizer_batcher_n_clusters_above_batch_size",
            clustering_tool=DummySingleSizeClusteringTool(),
            allow_existing=False,
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            n_clusters=10,
            descriptor=None,
            vectorizer=None,
            shuffle=False,
            generator=None,
        )

        batches = list(batch_sampler)
        assert len(batches) == 4
        for batch in batches:
            assert len(batch) == 5

        batches_indices = [idx for batch in batches for idx in batch]
        assert batches_indices == list(range(20))

    def test_n_clusters_below_batch_size_with_stop_strategy(self):
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        clusterizer = GoldClusterizer(
            table_path="unit_test.clusterizer_batcher_n_clusters_below_batch_size",
            clustering_tool=DummySingleSizeClusteringTool(),
            allow_existing=False,
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            n_clusters=4,
            descriptor=None,
            vectorizer=None,
            shuffle=False,
            generator=None,
            strategy=ExhaustedClusterStrategy.STOP,
        )

        batches = list(batch_sampler)
        assert (
            len(batches) == 3
        )  # 1st cluster is always drawn twice per batch and is exhausted after the 3rd one

    def test_n_clusters_below_batch_size_with_exclude_strategy(self):
        dataset = DummyDataset(
            [{"vectorized": torch.rand(4), "idx": idx} for idx in range(20)]
        )
        clusterizer = GoldClusterizer(
            table_path="unit_test.clusterizer_batcher_n_clusters_below_batch_size",
            clustering_tool=DummySingleSizeClusteringTool(),
            allow_existing=False,
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            n_clusters=4,
            descriptor=None,
            vectorizer=None,
            shuffle=False,
            generator=None,
            strategy=ExhaustedClusterStrategy.EXCLUDE,
        )

        batches = list(batch_sampler)
        assert len(batches) == 4

    @pytest.mark.parametrize(
        "strategy",
        list(ExhaustedClusterStrategy),
        ids=lambda strategy: strategy.value,
    )
    def test_get_sampling_details(self, strategy):
        generator = torch.Generator().manual_seed(1)
        batch_sampler = make_multi_size_batch_sampler(generator, strategy)

        state = generator.get_state()
        details = batch_sampler.get_sampling_details(n_epochs=2)
        assert torch.equal(generator.get_state(), state)

        first_epoch_steps = details["steps_per_epoch"][0]
        state = generator.get_state()
        assert batch_sampler.get_sampling_details(n_steps=first_epoch_steps + 1) == {
            "steps_per_epoch": [first_epoch_steps, 1],
            "samples_per_step": details["samples_per_step"][: first_epoch_steps + 1],
        }

        assert torch.equal(generator.get_state(), state)

        epochs = [list(batch_sampler) for _ in range(2)]
        assert details == get_sampling_details_from_epochs(epochs)

        details = batch_sampler.get_sampling_details(n_epochs=2)
        epochs = [list(batch_sampler) for _ in range(2)]
        assert details == get_sampling_details_from_epochs(epochs)

    @pytest.mark.parametrize(
        "duration, match",
        [
            ({}, "Exactly one of n_epochs and n_steps must be specified"),
            (
                {"n_epochs": 1, "n_steps": 1},
                "Exactly one of n_epochs and n_steps must be specified",
            ),
            ({"n_epochs": 0}, "n_epochs must be a positive integer"),
            ({"n_steps": 0}, "n_steps must be a positive integer"),
            ({"n_epochs": 1}, "A generator is required"),
        ],
        ids=[
            "no_duration",
            "two_durations",
            "zero_epochs",
            "zero_steps",
            "no_generator",
        ],
    )
    def test_get_sampling_details_failure(self, duration, match):
        batch_sampler = make_multi_size_batch_sampler(generator=None)
        with pytest.raises(ValueError, match=match):
            batch_sampler.get_sampling_details(**duration)


@pytest.fixture
def make_curriculum_sampler():
    def make_sampler(weights=None, **kwargs):
        if weights is None:
            weights = {0: 4.0, 1: 1.0, 2: 3.0, 3: 2.0, 4: 5.0}
        dataset = DummyDataset([{} for _ in weights])
        weigher = Mock(spec=GoldDensityWeigher)
        weigher.weight_key = "density"
        weigher.get_weights_per_idx.return_value = weights
        options = dict(batch_size=2, start_ratio=0.4, full_data_epoch=4, shuffle=False)
        options.update(kwargs)
        return GoldDensityWeightsCurriculumBatchSampler(
            dataset, weigher=weigher, **options
        )

    return make_sampler


class TestGoldDensityWeightsCurriculumBatchSampler:
    @pytest.mark.parametrize(
        "pacing, counts, midpoint_progress, midpoint_ratio",
        [
            pytest.param(
                PacingFunction.LINEAR, [2, 3, 4, 5, 5, 5], 0.5, 0.7, id="linear"
            ),
            pytest.param(
                PacingFunction.ROOT,
                [2, 4, 5, 5, 5, 5],
                0.7071067812,
                0.8242640687,
                id="root",
            ),
            pytest.param(PacingFunction.STEP, [2, 2, 2, 2, 5, 5], 0.0, 0.4, id="step"),
            pytest.param(
                PacingFunction.EXPONENTIAL,
                [2, 3, 4, 4, 5, 5],
                0.3775406688,
                0.6265244013,
                id="exponential",
            ),
        ],
    )
    def test_pacing_and_easy_to_hard_order(
        self, make_curriculum_sampler, pacing, counts, midpoint_progress, midpoint_ratio
    ):
        pacing_function = pacing.pacing_function
        assert [pacing_function(t) for t in (0.0, 0.5, 1.0)] == pytest.approx(
            [0.0, midpoint_progress, 1.0]
        )

        sampler = make_curriculum_sampler(pacing=pacing)
        assert sampler.get_info_for_epoch(2)["ratio"] == pytest.approx(midpoint_ratio)
        assert sampler.get_info_for_epoch(5)["ratio"] == 1.0
        for epoch, count in enumerate(counts):
            assert sampler.get_info_for_epoch(epoch)["num_samples"] == count
            assert [index for batch in sampler for index in batch] == [1, 3, 2, 0, 4][
                :count
            ]

    @pytest.mark.parametrize(
        "size, options, admitted, batches",
        [
            pytest.param(
                5, {"start_ratio": 1}, 5, [[0, 1], [2, 3], [4]], id="partial-last"
            ),
            pytest.param(
                5,
                {"start_ratio": 1, "drop_last": True},
                5,
                [[0, 1], [2, 3]],
                id="drop-last",
            ),
            pytest.param(
                5, {"batch_size": 3, "drop_last": True}, 2, [], id="no-full-batch"
            ),
            pytest.param(
                100,
                {"start_ratio": 0.07, "batch_size": 3},
                7,
                [[0, 1, 2], [3, 4, 5], [6]],
                id="integer-rounding",
            ),
        ],
    )
    def test_batch_counts_match_iteration(
        self, make_curriculum_sampler, size, options, admitted, batches
    ):
        sampler = make_curriculum_sampler(
            weights={idx: float(idx) for idx in range(size)}, **options
        )
        assert len(sampler) == len(batches)
        assert sampler.get_info_for_epoch(0) == {
            "epoch": 0,
            "batch_size": sampler.batch_size,
            "ratio": sampler.start_ratio,
            "num_samples": admitted,
            "num_yielded_samples": sum(map(len, batches)),
            "num_batches": len(batches),
        }
        assert list(sampler) == batches
        assert sampler.state_dict()["next_epoch"] == 1

    def test_iterators_reserve_epoch_on_first_advance(self, make_curriculum_sampler):
        sampler = make_curriculum_sampler()
        pending = iter(sampler)
        assert sampler.state_dict()["next_epoch"] == 0

        first = iter(sampler)
        assert next(first) == [1, 3]
        assert sampler.state_dict()["next_epoch"] == 1

        sampler.set_epoch(4)
        assert list(first) == []
        assert list(pending) == [[1, 3], [2, 0], [4]]
        assert sampler.state_dict()["next_epoch"] == 5

    def test_epoch_info_and_length_leave_shuffling_unchanged(
        self, make_curriculum_sampler
    ):
        generator = torch.Generator().manual_seed(73)
        sampler = make_curriculum_sampler(generator=generator, shuffle=True)
        initial_state = generator.get_state()
        assert len(sampler) == 1
        assert sampler.get_info_for_epoch(3)["num_batches"] == 3
        assert sampler.state_dict()["next_epoch"] == 0
        assert torch.equal(generator.get_state(), initial_state)

    def test_checkpoint_restores_settings_and_replays_advanced_generator(
        self, make_curriculum_sampler
    ):
        generator = torch.Generator().manual_seed(812)
        sampler = make_curriculum_sampler(generator=generator, shuffle=True)
        initial_state = generator.get_state()
        list(sampler)
        state = sampler.state_dict()
        saved_generator_state = state["config"]["generator_state"].clone()
        assert not torch.equal(saved_generator_state, initial_state)
        expected_batches = list(sampler)

        resumed = make_curriculum_sampler(batch_size=3, start_ratio=1, drop_last=True)
        resumed.load_state_dict(state)
        assert resumed.batch_size == 2
        assert resumed.start_ratio == 0.4
        assert resumed.shuffle
        assert not resumed.drop_last
        assert torch.equal(resumed.generator.get_state(), saved_generator_state)
        assert list(resumed) == expected_batches
        assert torch.equal(state["config"]["generator_state"], saved_generator_state)

        resumed_state = resumed.generator.get_state()
        resumed.state_dict()["config"]["generator_state"].zero_()
        assert torch.equal(resumed.generator.get_state(), resumed_state)

    @pytest.mark.parametrize(
        "change, weights, match",
        [
            pytest.param(
                lambda state: state["config"].update(batch_size=0),
                None,
                "batch_size",
                id="invalid-config",
            ),
            pytest.param(
                lambda state: state["config"].update(generator_state=torch.zeros(2)),
                None,
                "CPU uint8 tensor",
                id="invalid-generator-state",
            ),
            pytest.param(
                lambda state: state.pop("ranking_fingerprint"),
                None,
                "ranking fingerprint",
                id="missing-ranking",
            ),
            pytest.param(
                None,
                {0: 5.0, 1: 1.0, 2: 3.0, 3: 2.0, 4: 4.0},
                "ranking fingerprint",
                id="different-ranking",
            ),
        ],
    )
    def test_invalid_checkpoint_leaves_sampler_unchanged(
        self, make_curriculum_sampler, change, weights, match
    ):
        sampler = make_curriculum_sampler(generator=torch.Generator().manual_seed(812))
        sampler.set_epoch(4)
        state = sampler.state_dict()
        if change is not None:
            change(state)

        generator = torch.Generator().manual_seed(7)
        resumed = make_curriculum_sampler(
            weights=weights, batch_size=3, generator=generator
        )
        initial_state = generator.get_state()
        with pytest.raises(ValueError, match=match):
            resumed.load_state_dict(state)
        assert resumed.state_dict()["next_epoch"] == 0
        assert resumed.batch_size == 3
        assert resumed.generator is generator
        assert torch.equal(generator.get_state(), initial_state)

    @pytest.mark.parametrize(
        "options, match",
        [
            pytest.param({"batch_size": True}, "batch_size", id="boolean-batch-size"),
            pytest.param({"start_ratio": 0}, "start_ratio", id="zero-start-ratio"),
            pytest.param(
                {"start_ratio": 1.1}, "start_ratio", id="start-ratio-above-one"
            ),
            pytest.param(
                {"full_data_epoch": 0}, "full_data_epoch", id="zero-full-data-epoch"
            ),
            pytest.param({"pacing": "linear"}, "pacing", id="non-enum-pacing"),
            pytest.param({"shuffle": 1}, "shuffle", id="non-boolean-shuffle"),
        ],
    )
    def test_rejects_invalid_options(self, make_curriculum_sampler, options, match):
        with pytest.raises(ValueError, match=match):
            make_curriculum_sampler(**options)


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestCurriculumDensityIntegration:
    def test_knn_ranks_nested_subset_positions_including_repeats_and_ties(self):
        base = DummyDataset(
            [
                {
                    "idx": idx,
                    "idx_vector": idx + 100,
                    "vectorized": torch.tensor([value, 0.0]),
                }
                for idx, value in [(41, 20.0), (88, 0.0), (14, 5.0), (9, -5.0)]
            ]
        )
        subset = Subset(Subset(base, [2, 0, 1, 3]), [1, 2, 3, 2, 0])
        weigher = GoldDensityWeigher(
            "unit_test.curriculum_knn",
            weigher=GoldKnnDensityWeighingTool(k=1),
            vectorized_key="vectorized",
            batch_size=2,
        )
        sampler = GoldDensityWeightsCurriculumBatchSampler(
            subset, 2, weigher, start_ratio=1, shuffle=False
        )
        assert list(sampler) == [[1, 3], [2, 4], [0]]
        assert [sample["idx"] for sample in subset] == [41, 88, 9, 88, 14]

    def test_composed_stages_rank_mean_vector_scores_with_custom_weight_key(
        self, descriptor, vectorizer
    ):
        dataset = DummyDataset(
            [
                {
                    "idx": 1000 - i,
                    "data": torch.tensor([[left, right], [0.0, 0.0]]),
                }
                for i, (left, right) in enumerate(
                    [(0.0, 8.0), (2.0, 3.0), (1.0, 1.0), (7.0, 7.0)]
                )
            ]
        )
        weigher = GoldDensityWeigher(
            "unit_test.curriculum_composed",
            weigher=ColumnDensityWeigher(),
            vectorized_key="vectorized",
            weight_key="density",
            batch_size=2,
            allow_existing=False,
        )
        sampler = GoldDensityWeightsCurriculumBatchSampler(
            dataset,
            2,
            weigher,
            descriptor=descriptor,
            vectorizer=vectorizer,
            start_ratio=1,
            shuffle=False,
        )
        assert list(sampler) == [[2, 1], [0, 3]]

    def test_incomplete_density_table_is_rejected(self):
        dataset = DummyDataset(
            [{"vectorized": torch.tensor([float(index), 0.0])} for index in range(5)]
        )
        weigher = GoldDensityWeigher(
            "unit_test.curriculum_incomplete",
            weigher=ColumnDensityWeigher(),
            vectorized_key="vectorized",
            batch_size=2,
            max_batches=1,
            allow_existing=False,
        )
        with pytest.raises(
            ValueError, match="exactly one entry for every local dataset position"
        ):
            GoldDensityWeightsCurriculumBatchSampler(
                dataset, 2, weigher, start_ratio=1, shuffle=False
            )


class TestGetIndicesPerClusterForSubset:
    def test_basic(self):
        result = get_indices_per_cluster_for_subset(
            indices_per_cluster={0: [10, 20], 1: [30]},
            indices_in_subset=[10, 20, 30],
        )
        assert sorted(result[0]) == [0, 1]
        assert sorted(result[1]) == [
            2,
        ]

    def test_multiple_duplicates_in_subset(self):
        result = get_indices_per_cluster_for_subset(
            indices_per_cluster={
                0: [5, 7],
            },
            indices_in_subset=[5, 7, 7, 5],
        )
        assert sorted(result[0]) == [0, 1, 2, 3]

    def test_raises_when_dataset_index_not_in_subset(self):
        with pytest.raises(
            KeyError,
        ):
            get_indices_per_cluster_for_subset(
                indices_per_cluster={
                    0: [5],
                },
                indices_in_subset=[0, 1, 2],
            )

    def test_empty_dataset_indices(self):
        result = get_indices_per_cluster_for_subset(
            indices_per_cluster={
                0: [],
            },
            indices_in_subset=[0, 1, 2],
        )
        assert result[0] == []
