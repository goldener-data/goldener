import numpy as np
import pytest
import torch

import pixeltable as pxt

from goldener.describe import GoldDescriptor
from goldener.embed import GoldTorchEmbeddingToolConfig, GoldTorchEmbeddingTool
from goldener.vectorize import GoldTensorVectorizationTool


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 4, 3, padding=1)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        return x


@pytest.fixture
def embedder():
    model = DummyModel()
    config = GoldTorchEmbeddingToolConfig(model=model, layers=None)
    return GoldTorchEmbeddingTool(config)


@pytest.fixture
def vectorizer():
    return GoldTensorVectorizationTool()


class DummyDataset:
    def __init__(self, dataset_len: int = 2, add_target: bool = False):
        self.dataset_len = dataset_len
        self.add_target = add_target

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, idx):
        sample = {"data": torch.zeros(3, 8, 8), "idx": idx, "label": "dummy"}

        if not self.add_target:
            return sample

        return sample | {"target": torch.ones(1, 8, 8)}


class DummyMultiSizeDataset:
    """Dataset that returns items with different spatial sizes."""

    _sizes = [(3, 8, 8), (3, 16, 16)]

    def __len__(self):
        return len(self._sizes)

    def __getitem__(self, idx):
        return {"data": torch.zeros(self._sizes[idx]), "idx": idx, "label": "dummy"}


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestGoldDescriptor:
    def test_description(self, embedder):
        descriptor = GoldDescriptor(
            "unit_test.description", embedder, device=torch.device("cpu")
        )
        source = DummyDataset()
        table = descriptor.describe_in_table(source)
        rows = table.collect()
        assert {row["idx"] for row in rows} == {0, 1}
        assert all(row["embeddings"].shape == (4, 8, 8) for row in rows)
        table.where(table.idx == 1).update({"embeddings": None})
        assert table.where(table.idx == 1).collect()[0]["embeddings"] is None
        restored = descriptor.describe_in_table(source).collect()
        assert len(restored) == 2
        expected = {row["idx"]: row["embeddings"] for row in rows}
        for row in restored:
            np.testing.assert_array_equal(row["embeddings"], expected[row["idx"]])

    def test_retains_input_before_transform(self, embedder):
        descriptor = GoldDescriptor(
            "unit_test.description",
            embedder,
            device=torch.device("cpu"),
            include_tensors_in_table=True,
            transform=lambda x: x.float() / 255,
            batch_size=2,
        )
        source = [
            {"idx": idx, "data": torch.full((3, 8, 8), 255, dtype=torch.uint8)}
            for idx in range(2)
        ]
        expected = embedder.embed_and_fuse(torch.ones(2, 3, 8, 8)).detach().numpy()
        rows = descriptor.describe_in_table(source).collect()
        assert all(row["data"].dtype == np.uint8 for row in rows)
        np.testing.assert_array_equal(
            np.stack([row["data"] for row in rows]), np.full((2, 3, 8, 8), 255)
        )
        np.testing.assert_allclose(
            np.stack([row["embeddings"] for row in rows]), expected
        )

    def test_validates_transformed_model_input(self, embedder):
        descriptor = GoldDescriptor(
            "unit_test.description", embedder, transform=lambda x: x.long()
        )
        with pytest.raises(ValueError, match="data must be a batched floating tensor"):
            descriptor.estimate_computation_time(DummyDataset())

    def test_vectorized_description_resumes_by_sample(self, embedder, vectorizer):
        source = DummyDataset(add_target=True)
        descriptor = GoldDescriptor(
            "unit_test.description",
            embedder,
            vectorizer=vectorizer,
            max_batches=1,
            device=torch.device("cpu"),
        )
        partial = descriptor.describe_in_table(source)
        assert partial.count() == 64
        descriptor.max_batches = None
        rows = list(descriptor.describe_in_dataset(source))
        assert len(rows) == 128
        assert {(r["idx"], r["idx_vector"]) for r in rows} == {
            (i // 64, i) for i in range(128)
        }
        assert all(r["embeddings"].shape == (4,) for r in rows)

    def test_descriptor_forwards_target_filter_to_vectorizer(
        self, embedder, vectorizer
    ):
        target = np.zeros((1, 8, 8), dtype=np.float32)
        target[0, 0, 0] = 1
        source = pxt.create_table(
            "unit_test.source",
            source=[
                {
                    "idx": 7,
                    "data": np.zeros((3, 8, 8), dtype=np.float32),
                    "target": target,
                }
            ],
        )
        descriptor = GoldDescriptor(
            "unit_test.description",
            embedder,
            vectorizer=vectorizer,
            device=torch.device("cpu"),
            label_key="label",
            target_to_label={(1,): "foreground", (0,): "background"},
            exclude_full_zero_target=True,
        )
        assert descriptor.estimate_computation_time(source) is not None
        (row,) = descriptor.describe_in_table(source).collect()
        assert (row["idx"], row["label"], row["embeddings"].shape) == (
            7,
            "foreground",
            (4,),
        )

    def test_describe_with_force_fix_description_false(self, embedder):
        desc = GoldDescriptor(
            table_path="unit_test.test_describe",
            embedder=embedder,
            force_fix_description=False,
            batch_size=1,
            device=torch.device("cpu"),
            allow_existing=False,
        )
        table = desc.describe_in_table(DummyMultiSizeDataset())

        assert table.count() == 2
        rows = table.collect()
        assert rows[0]["embeddings"].shape != rows[1]["embeddings"].shape
