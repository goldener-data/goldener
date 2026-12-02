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
)
from goldener.organize import (
    ExhaustedClusterStrategy,
    get_indices_per_cluster_for_subset,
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

    @pytest.mark.parametrize(
        "use_descriptor",
        [
            pytest.param(True, id="descriptor"),
            pytest.param(False, id="vectorizer-only"),
        ],
    )
    def test_with_preprocessing(
        self, descriptor, vectorizer, clusterizer, use_descriptor
    ):
        subset = Subset(
            DummyDataset([{"data": torch.rand(4, 1), "idx": idx} for idx in range(40)]),
            range(0, 40, 2),
        )
        if not use_descriptor:
            vectorizer.data_key = "data"
        kwargs = {
            "clusterizer": clusterizer,
            "batch_size": 5,
            "descriptor": descriptor if use_descriptor else None,
            "vectorizer": vectorizer,
            "force_same_size": True,
            "shuffle": False,
        }

        with pytest.raises(ValueError, match="Wrap dataset inputs in UniqueDataset"):
            GoldClusterizedBatchSampler(dataset=subset, **kwargs)

        sampler = GoldClusterizedBatchSampler(
            dataset=UniqueDataset(subset, "training-subset"), **kwargs
        )
        first_stage = descriptor if use_descriptor else vectorizer
        metadata = pxt.get_table(first_stage.table_path).get_metadata()[
            "custom_metadata"
        ]
        assert (
            metadata["goldener"][first_stage.doer_id]["input_id"] == "training-subset"
        )
        assert list(sampler) == [list(range(i, i + 5)) for i in range(0, 20, 5)]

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
