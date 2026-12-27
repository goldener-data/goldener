import math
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
)
from goldener.torch_utils import UniqueDataset, collate_keeping_sequences_as_sequences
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


@pytest.fixture
def vector_descriptor(descriptor):
    descriptor.description_key = "vectorized"
    descriptor.vectorizer = GoldTensorVectorizationTool()
    return descriptor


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
    descriptor: GoldDescriptor,
    generator: torch.Generator | None,
    strategy: ExhaustedClusterStrategy = ExhaustedClusterStrategy.RESTART,
) -> GoldClusterizedBatchSampler:
    dataset = UniqueDataset(
        DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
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
        descriptor=descriptor,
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
    def test_simple_usage(self, clusterizer, vector_descriptor):
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=vector_descriptor,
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

    @pytest.mark.parametrize("shuffle", [False, True])
    def test_iteration_random_state(self, clusterizer, vector_descriptor, shuffle):
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
        )
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=vector_descriptor,
            vectorizer=None,
            force_same_size=True,
            shuffle=shuffle,
            generator=None,
        )
        rng_state = torch.random.get_rng_state()
        batches = [batch for batch in batch_sampler]
        if shuffle:
            assert not torch.equal(torch.random.get_rng_state(), rng_state)
        else:
            assert torch.equal(torch.random.get_rng_state(), rng_state)
        assert len(batches) == 4
        assert sorted(idx for batch in batches for idx in batch) == list(range(20))

    def test_multi_size_cluster(self, vector_descriptor):
        table_path = "unit_test.clusterizer_batcher"

        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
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
            descriptor=vector_descriptor,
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

    def test_with_preprocessing(self, descriptor, vectorizer, clusterizer):
        subset = Subset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(40)]),
            range(0, 40, 2),
        )
        kwargs = {
            "clusterizer": clusterizer,
            "batch_size": 5,
            "descriptor": descriptor,
            "vectorizer": vectorizer,
            "force_same_size": True,
            "shuffle": False,
        }

        with pytest.raises(ValueError, match="Wrap dataset inputs in UniqueDataset"):
            GoldClusterizedBatchSampler(dataset=subset, **kwargs)

        sampler = GoldClusterizedBatchSampler(
            dataset=UniqueDataset(subset, "training-subset"), **kwargs
        )
        metadata = pxt.get_table(descriptor.table_path).get_metadata()[
            "custom_metadata"
        ]
        assert metadata["goldener"][descriptor.doer_id]["input_id"] == "training-subset"
        assert list(sampler) == [list(range(i, i + 5)) for i in range(0, 20, 5)]

    def test_force_set_size_failure(self, vector_descriptor):
        table_path = "unit_test.clusterizer_batcher"
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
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
                descriptor=vector_descriptor,
                vectorizer=None,
                force_same_size=True,
                shuffle=False,
                generator=None,
            )

    def test_with_generator(self, clusterizer, vector_descriptor):
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
        )
        clusterizer.allow_existing = True
        vector_descriptor.allow_existing = True
        generator = torch.Generator().manual_seed(42)
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=dataset,
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=vector_descriptor,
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
            descriptor=vector_descriptor,
            vectorizer=None,
            force_same_size=True,
            shuffle=True,
            generator=generator,
        )
        shuffled_batches_2 = [batch for batch in batch_sampler]

        assert shuffled_batches_1 == shuffled_batches_2

    def test_with_subset(self, clusterizer, vector_descriptor):
        dataset = DummyDataset(
            [{"data": torch.rand(4, 1), "sample_id": idx} for idx in range(20)]
        )
        subset = Subset(Subset(dataset, [0, 4, 9, 14, 19]), [4, 2, 4, 1, 3])
        batch_sampler = GoldClusterizedBatchSampler(
            dataset=UniqueDataset(subset, "dataset"),
            clusterizer=clusterizer,
            batch_size=5,
            descriptor=vector_descriptor,
            force_same_size=True,
            shuffle=False,
        )
        batches = list(batch_sampler)
        assert batches == [[0, 1, 2, 3, 4]]
        assert [subset[position]["sample_id"] for position in batches[0]] == [
            19,
            9,
            19,
            4,
            14,
        ]

    def test_n_clusters_above_batch_size(self, vector_descriptor):
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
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
            descriptor=vector_descriptor,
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

    def test_n_clusters_below_batch_size_with_stop_strategy(self, vector_descriptor):
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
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
            descriptor=vector_descriptor,
            vectorizer=None,
            shuffle=False,
            generator=None,
            strategy=ExhaustedClusterStrategy.STOP,
        )

        batches = list(batch_sampler)
        # 1st cluster is always drawn twice per batch and is exhausted after the 3rd one
        assert len(batches) == 3

    def test_n_clusters_below_batch_size_with_exclude_strategy(self, vector_descriptor):
        dataset = UniqueDataset(
            DummyDataset([{"data": torch.rand(4, 1)} for _ in range(20)]), "dataset"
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
            descriptor=vector_descriptor,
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
    def test_get_sampling_details(self, vector_descriptor, strategy):
        generator = torch.Generator().manual_seed(1)
        batch_sampler = make_multi_size_batch_sampler(
            vector_descriptor, generator, strategy
        )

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
    def test_get_sampling_details_failure(self, vector_descriptor, duration, match):
        batch_sampler = make_multi_size_batch_sampler(vector_descriptor, generator=None)
        with pytest.raises(ValueError, match=match):
            batch_sampler.get_sampling_details(**duration)


@pytest.fixture
def make_curriculum_sampler():
    def make_sampler(weights=None, **kwargs):
        if weights is None:
            weights = {0: 4.0, 1: 1.0, 2: 3.0, 3: 2.0, 4: 5.0}
        dataset = UniqueDataset(DummyDataset([{} for _ in weights]), "dataset")
        weigher = Mock(spec=GoldDensityWeigher)
        weigher.weight_key = "density"
        weigher.get_weights_per_idx.return_value = weights
        options = dict(batch_size=2, start_ratio=0.4, full_data_epoch=4, shuffle=False)
        options.update(kwargs)
        return GoldDensityWeightsCurriculumBatchSampler(
            dataset, weigher=weigher, descriptor=Mock(spec=GoldDescriptor), **options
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
                id="integer-count-boundary",
            ),
            pytest.param(
                3,
                {"start_ratio": math.nextafter(1 / 3, 1), "batch_size": 2},
                2,
                [[0, 1]],
                id="just-above-integer-count",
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
    def test_knn_ranks_nested_subset_positions_including_repeats_and_ties(
        self, vector_descriptor
    ):
        base = DummyDataset(
            [
                {
                    "sample_id": idx,
                    "data": torch.tensor([[value], [0.0]]),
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
            UniqueDataset(subset, "dataset"),
            2,
            weigher,
            vector_descriptor,
            start_ratio=1,
            shuffle=False,
        )
        assert list(sampler) == [[1, 3], [2, 4], [0]]
        assert [sample["sample_id"] for sample in subset] == [41, 88, 9, 88, 14]

    def test_composed_stages_rank_mean_vector_scores_with_custom_weight_key(
        self, descriptor, vectorizer
    ):
        dataset = UniqueDataset(
            DummyDataset(
                [
                    {"data": torch.tensor([[left, right], [0.0, 0.0]])}
                    for left, right in [(0.0, 8.0), (2.0, 3.0), (1.0, 1.0), (7.0, 7.0)]
                ]
            ),
            "dataset",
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
