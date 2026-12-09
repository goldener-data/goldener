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


class TestGoldClusterizedBatchSampler:
    def setup_method(self):
        pxt.drop_dir("unit_test", force=True)
        pxt.create_dir("unit_test", if_exists="ignore")

    def teardown_method(self):
        pxt.drop_dir("unit_test", force=True)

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


class TestGoldCurriculumBatchSampler:
    def setup_method(self):
        pxt.drop_dir("unit_test", force=True)
        pxt.create_dir("unit_test", if_exists="ignore")

    def teardown_method(self):
        pxt.drop_dir("unit_test", force=True)

    def make_sampler(self, *, name="curriculum", values=None, batch_size=2, **kwargs):
        values = [4.0, 1.0, 3.0, 2.0, 5.0] if values is None else values
        dataset = DummyDataset(
            [
                {"idx": 100 + i * 10, "vectorized": torch.tensor([v, 0.0])}
                for i, v in enumerate(values)
            ]
        )
        weigher = GoldDensityWeigher(
            f"unit_test.{name}",
            weigher=ColumnDensityWeigher(),
            vectorized_key="vectorized",
            weight_key="density",
            batch_size=2,
            allow_existing=False,
        )
        options = {
            "start_ratio": 0.4,
            "full_data_epoch": 4,
            "shuffle": False,
        }
        options.update(kwargs)
        return dataset, GoldDensityWeightsCurriculumBatchSampler(
            dataset=dataset,
            batch_size=batch_size,
            weigher=weigher,
            **options,
        )

    @pytest.mark.parametrize(
        "pacing, expected, midpoint_progress",
        [
            (PacingFunction.LINEAR, [2, 3, 4, 5, 5], 0.5),
            (PacingFunction.ROOT, [2, 4, 5, 5, 5], 0.7071067812),
            (PacingFunction.STEP, [2, 2, 2, 2, 5], 0.0),
            (PacingFunction.EXPONENTIAL, [2, 3, 4, 4, 5], 0.3775406688),
        ],
    )
    def test_pacing_and_easy_to_hard_order(self, pacing, expected, midpoint_progress):
        g = pacing.pacing_function
        assert g(0.0) == 0.0
        assert g(0.5) == pytest.approx(midpoint_progress)
        assert g(1.0) == 1.0
        _, sampler = self.make_sampler(pacing=pacing)
        midpoint_ratio = (
            sampler.start_ratio + (1 - sampler.start_ratio) * midpoint_progress
        )
        assert sampler.get_info_for_epoch(2)["ratio"] == pytest.approx(midpoint_ratio)
        for epoch, count in enumerate(expected):
            info = sampler.get_info_for_epoch(epoch)
            assert info["num_samples"] == count
            sampler.set_epoch(epoch)
            batches = list(sampler)
            selected = [index for batch in batches for index in batch]
            assert selected == [1, 3, 2, 0, 4][:count]
        assert sampler.get_info_for_epoch(5)["ratio"] == 1.0
        assert sampler.get_info_for_epoch(5)["num_samples"] == 5

    def test_local_ids_rank_ties_and_subset_mapping(self):
        base = DummyDataset(
            [
                {"idx": 41, "vectorized": torch.tensor([2.0, 0.0])},
                {"idx": 88, "vectorized": torch.tensor([1.0, 0.0])},
                {"idx": 14, "vectorized": torch.tensor([1.0, 0.0])},
            ]
        )
        subset = Subset(Subset(base, [2, 1, 2]), [2, 0, 1])
        weigher = GoldDensityWeigher(
            "unit_test.curriculum_subset",
            weigher=ColumnDensityWeigher(),
            vectorized_key="vectorized",
            batch_size=2,
            allow_existing=False,
        )
        sampler = GoldDensityWeightsCurriculumBatchSampler(
            subset,
            2,
            weigher,
            start_ratio=1,
            shuffle=False,
        )
        assert list(sampler) == [[0, 1], [2]]

    def test_real_knn_density_weigher(self):
        dataset = DummyDataset(
            [
                {"vectorized": torch.tensor([value, 0.0])}
                for value in [20.0, 0.1, 4.0, 0.0, 9.0, 0.2, 1.0]
            ]
        )
        weigher = GoldDensityWeigher(
            "unit_test.curriculum_knn",
            weigher=GoldKnnDensityWeighingTool(k=1),
            vectorized_key="vectorized",
            batch_size=3,
            allow_existing=False,
        )
        sampler = GoldDensityWeightsCurriculumBatchSampler(
            dataset,
            7,
            weigher,
            start_ratio=1,
            shuffle=False,
        )
        assert [index for batch in sampler for index in batch] == [1, 3, 5, 6, 2, 4, 0]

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

    def test_state_replays_advanced_generator_and_validates_config(self):
        generator = torch.Generator().manual_seed(812)
        _, sampler = self.make_sampler(generator=generator, shuffle=True)
        initial_generator_state = generator.get_state().clone()
        list(sampler)
        state = sampler.state_dict()
        state_copy = state["generator_state"].clone()
        assert not torch.equal(initial_generator_state, state_copy)
        next_batches = list(sampler)

        _, resumed = self.make_sampler(
            name="curriculum_resume", generator=torch.Generator(), shuffle=True
        )
        replay_state = dict(state, generator_state=state_copy)
        resumed.load_state_dict(replay_state)
        assert list(resumed) == next_batches
        assert torch.equal(state["generator_state"], state_copy)

        snapshot = resumed.state_dict()
        snapshot["generator_state"].zero_()
        assert not torch.equal(
            snapshot["generator_state"], resumed.generator.get_state()
        )

        bad = dict(state)
        bad["config"] = (*state["config"][:-1], 99)
        before = resumed.state_dict()
        with pytest.raises(ValueError, match="configuration"):
            resumed.load_state_dict(bad)
        assert resumed.state_dict()["next_epoch"] == before["next_epoch"]
        assert torch.equal(
            resumed.state_dict()["generator_state"], before["generator_state"]
        )

        bad_generator_state = dict(replay_state, generator_state=torch.zeros(2))
        with pytest.raises(ValueError, match="CPU uint8 tensor"):
            resumed.load_state_dict(bad_generator_state)
        assert torch.equal(
            resumed.state_dict()["generator_state"], before["generator_state"]
        )

        _, differently_ranked = self.make_sampler(
            name="curriculum_different_rank",
            values=[5.0, 1.0, 3.0, 2.0, 4.0],
            shuffle=True,
        )
        with pytest.raises(ValueError, match="ranking"):
            differently_ranked.load_state_dict(replay_state)

    def test_len_info_drop_last_and_epoch_reservation(self):
        generator = torch.Generator().manual_seed(73)
        _, sampler = self.make_sampler(
            start_ratio=1, drop_last=True, generator=generator
        )
        assert len(sampler) == 2
        generator_state = generator.get_state().clone()
        next_epoch = sampler.state_dict()["next_epoch"]
        sampler.get_info_for_epoch(3)
        len(sampler)
        assert sampler.state_dict()["next_epoch"] == next_epoch
        assert torch.equal(generator.get_state(), generator_state)
        assert sampler.get_info_for_epoch(0) == {
            "epoch": 0,
            "ratio": 1.0,
            "num_samples": 5,
            "num_yielded_samples": 4,
            "num_batches": 2,
        }
        first = iter(sampler)
        second = iter(sampler)
        assert next(first) == [1, 3]
        assert next(second) == [1, 3]
        assert list(first) == [[2, 0]]
        assert len(sampler) == 2

        _, variable = self.make_sampler(name="curriculum_variable_epoch")
        first_epoch = iter(variable)
        assert next(first_epoch) == [1, 3]
        variable.set_epoch(4)
        later_epoch = iter(variable)
        assert next(later_epoch) == [1, 3]
        assert list(first_epoch) == []
        assert [index for batch in later_epoch for index in batch] == [2, 0, 4]
        assert variable.state_dict()["next_epoch"] == 5

        _, zero_batches = self.make_sampler(
            name="curriculum_zero_batches",
            batch_size=3,
            start_ratio=0.4,
            drop_last=True,
        )
        assert len(zero_batches) == 0
        assert list(zero_batches) == []
        assert zero_batches.state_dict()["next_epoch"] == 1

    def test_rounding_and_invalid_inputs(self):
        dataset, sampler = self.make_sampler(values=list(range(100)), start_ratio=0.07)
        assert sampler.get_info_for_epoch(0)["num_samples"] == 7
        for kwargs, match in [
            ({"batch_size": True}, "batch_size"),
            ({"start_ratio": 0}, "start_ratio"),
            ({"start_ratio": 1.1}, "start_ratio"),
            ({"full_data_epoch": 0}, "full_data_epoch"),
            ({"pacing": "linear"}, "pacing"),
            ({"shuffle": 1}, "shuffle"),
        ]:
            values = {
                "batch_size": 2,
                "weigher": sampler.weigher,
                "start_ratio": 0.4,
                "full_data_epoch": 4,
                "shuffle": False,
            }
            values.update(kwargs)
            with pytest.raises(ValueError, match=match):
                GoldDensityWeightsCurriculumBatchSampler(dataset=dataset, **values)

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
