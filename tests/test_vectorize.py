import numpy as np
import pixeltable as pxt
import pytest
import torch

from goldener import GoldVectorizer
from goldener.vectorize import (
    Filter2DWithCount,
    FilterLocation,
    GoldTensorVectorizationTool,
    Vectorized,
    unwrap_vectors_in_batch,
    vectorize_and_unwrap_in_batch,
)


class TestGoldTensorVectorizationTool:
    def make_tensor(self, shape=(2, 5, 2)):
        return torch.randint(0, 100, shape)

    def test_vectorize_no_y(self):
        x = self.make_tensor()
        v = GoldTensorVectorizationTool()
        vec = v.vectorize(x)
        assert vec.vectors.shape == (4, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 0, 1, 1]))

    def test_vectorize_with_different_channel_pos(self):
        x = self.make_tensor((2, 2, 5))
        v = GoldTensorVectorizationTool(channel_pos=2)
        vec = v.vectorize(x)
        assert vec.vectors.shape == (4, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 0, 1, 1]))

    def test_vectorize_with_y(self):
        x = self.make_tensor()
        y = torch.ones(2, 1, 2)
        y[0, 0, 0] = 0
        v = GoldTensorVectorizationTool()
        vec = v.vectorize(x, y)
        assert vec.vectors.shape == (3, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 1, 1]))

    def test_vectorize_with_y_and_full_zero(self):
        x = self.make_tensor((2, 2, 5))
        y = torch.zeros(2, 2)
        v = GoldTensorVectorizationTool(channel_pos=2)
        vec = v.vectorize(x, y)
        assert vec.vectors.shape == (4, 5)

    def test_vectorize_with_keep(self):
        x = self.make_tensor()
        keep = Filter2DWithCount(
            filter_count=1, filter_location=FilterLocation.START, keep=True
        )
        v = GoldTensorVectorizationTool(keep=keep)
        vec = v.vectorize(x)
        assert vec.vectors.shape == (2, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 1]))

    def test_vectorize_with_remove(self):
        x = self.make_tensor()
        remove = Filter2DWithCount(
            filter_count=1, filter_location=FilterLocation.END, keep=False
        )
        v = GoldTensorVectorizationTool(remove=remove)
        vec = v.vectorize(x)
        assert vec.vectors.shape == (2, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 1]))

    def test_vectorize_with_keep_and_remove(self):
        x = self.make_tensor((2, 5, 3))
        keep = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.START, keep=True
        )
        remove = Filter2DWithCount(
            filter_count=1, filter_location=FilterLocation.END, keep=False
        )
        v = GoldTensorVectorizationTool(keep=keep, remove=remove)
        vec = v.vectorize(x)
        assert vec.vectors.shape == (2, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 1]))

    def test_vectorize_with_random(self):
        x = self.make_tensor()
        v = GoldTensorVectorizationTool(
            random=Filter2DWithCount(
                filter_count=1, filter_location=FilterLocation.RANDOM, keep=True
            )
        )
        vec = v.vectorize(x)
        assert vec.vectors.shape == (2, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 1]))

    def test_vectorize_with_input_selection_tool(self):
        class FirstAndLastSelectionTool:
            def __init__(self):
                self.seen = None

            def select(self, x, k, anchors=None):
                self.seen = x.clone()
                assert k == 2
                assert anchors is None
                return [0, len(x) - 1]

        x = torch.arange(15).reshape(1, 3, 5)
        selection_tool = FirstAndLastSelectionTool()
        v = GoldTensorVectorizationTool(
            in_selection_tool=selection_tool,
            in_selection_size=2,
        )

        vec = v.vectorize(x)

        assert selection_tool.seen.shape == (5, 3)
        assert torch.equal(vec.vectors, selection_tool.seen[[0, 4]])
        assert torch.equal(vec.batch_indices, torch.tensor([0, 0]))

    def test_input_selection_runs_after_random_filter(self):
        class RecordingSelectionTool:
            def __init__(self):
                self.input_count = None

            def select(self, x, k, anchors=None):
                self.input_count = len(x)
                return list(range(k))

        selection_tool = RecordingSelectionTool()
        v = GoldTensorVectorizationTool(
            random=Filter2DWithCount(
                filter_count=3,
                filter_location=FilterLocation.RANDOM,
                keep=True,
                generator=torch.Generator().manual_seed(7),
            ),
            in_selection_tool=selection_tool,
            in_selection_size=2,
        )

        vec = v.vectorize(torch.arange(18).reshape(1, 3, 6))

        assert selection_tool.input_count == 3
        assert vec.vectors.shape == (2, 3)

    @pytest.mark.parametrize("size", [0, -1, 0.0, -0.5, 1.5])
    def test_input_selection_size_validation(self, size):
        with pytest.raises(ValueError, match="in_selection_size"):
            GoldTensorVectorizationTool(in_selection_size=size)

    def test_input_selection_accepts_fractional_size(self):
        class RecordingSelectionTool:
            def select(self, x, k, anchors=None):
                assert k == 2
                return list(range(k))

        vectorizer = GoldTensorVectorizationTool(
            in_selection_tool=RecordingSelectionTool(), in_selection_size=0.5
        )

        vec = vectorizer.vectorize(torch.arange(12).reshape(1, 3, 4))

        assert vec.vectors.shape == (2, 3)

    def test_vectorize_with_transform_y(self):
        x = self.make_tensor()
        shape = x.shape
        y = 10 * torch.ones((shape[0], 1, shape[2]))
        y[0, 0, 0] = 3
        y[1, 0, 0] = 3

        def transform_y(y):
            # Only keep rows where y > 5
            return (y > 5).to(torch.int64)

        v = GoldTensorVectorizationTool(transform_y=transform_y)
        vec = v.vectorize(x, y)
        assert vec.vectors.shape == (2, 5)
        assert torch.equal(vec.batch_indices, torch.tensor([0, 1]))

    def test_vectorize_shape_mismatch(self):
        x = self.make_tensor()
        y = torch.ones(2, 1, 3)
        v = GoldTensorVectorizationTool()
        with pytest.raises(ValueError):
            v.vectorize(x, y)

    def test_vectorize_2d_input(self):
        x = self.make_tensor((4, 5))
        v = GoldTensorVectorizationTool()
        with pytest.raises(ValueError):
            v.vectorize(x)

    def test_vectorizer_invalid_keep_type_random(self):
        # keep filter cannot be random
        keep = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.RANDOM,
            keep=True,
        )
        with pytest.raises(ValueError, match="keep"):
            GoldTensorVectorizationTool(keep=keep)

    def test_vectorizer_invalid_keep_type_not_keeping(self):
        # keep filter must have keep=True
        keep = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.START,
            keep=False,
        )
        with pytest.raises(ValueError, match="keep"):
            GoldTensorVectorizationTool(keep=keep)

    def test_vectorizer_invalid_remove_type_random(self):
        # remove filter cannot be random
        remove = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.RANDOM,
            keep=False,
        )
        with pytest.raises(ValueError, match="remove"):
            GoldTensorVectorizationTool(remove=remove)

    def test_vectorizer_invalid_remove_type_not_removing(self):
        # remove filter must have keep=False
        remove = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.START,
            keep=True,
        )
        with pytest.raises(ValueError, match="remove"):
            GoldTensorVectorizationTool(remove=remove)

    def test_vectorizer_invalid_random_type_not_random(self):
        # random filter must be random
        rand = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.START,
            keep=True,
        )
        with pytest.raises(ValueError, match="random"):
            GoldTensorVectorizationTool(random=rand)

    def test_vectorizer_invalid_random_type_not_keeping(self):
        # random filter must have keep=True so it selects indices to keep
        rand = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.RANDOM,
            keep=False,
        )
        with pytest.raises(ValueError, match="random"):
            GoldTensorVectorizationTool(random=rand)

    def test_vectorizer_valid_filters_combination(self):
        # Sanity check: valid combination should construct without errors
        keep = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.START,
            keep=True,
        )
        remove = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.END,
            keep=False,
        )
        rand = Filter2DWithCount(
            filter_count=1,
            filter_location=FilterLocation.RANDOM,
            keep=True,
        )
        v = GoldTensorVectorizationTool(keep=keep, remove=remove, random=rand)
        x = self.make_tensor()
        _ = v.vectorize(x)

    def test_vectorize_with_fusion_strategy_average(self):
        x = torch.tensor(
            [
                [
                    [1.0, 3.0, 5.0],
                    [2.0, 4.0, 6.0],
                ],
                [
                    [10.0, 30.0, 50.0],
                    [20.0, 40.0, 60.0],
                ],
            ]
        )

        from goldener.embed import EmbeddingFusionStrategy

        v = GoldTensorVectorizationTool(fusion_strategy=EmbeddingFusionStrategy.AVERAGE)
        vec = v.vectorize(x)

        assert vec.vectors.shape[0] == 2
        assert vec.vectors.shape[1] == 2

        expected_sample0 = torch.tensor([3.0, 4.0])
        expected_sample1 = torch.tensor([30.0, 40.0])

        assert torch.allclose(vec.vectors[0], expected_sample0)
        assert torch.allclose(vec.vectors[1], expected_sample1)

        assert torch.equal(vec.batch_indices, torch.tensor([0, 1]))


class TestFilter2DWithCount:
    def make_tensor(self):
        # 5x3 tensor with unique values for easy row checking
        return torch.arange(15).reshape(5, 3)

    def test_filter_start_keep(self):
        x = self.make_tensor()
        f = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.START, keep=True
        )
        assert f.generator_state is None
        f.update_generator_state(torch.zeros(4, dtype=torch.uint8))
        out = f.filter(x)
        assert out.shape[0] == 2
        assert torch.equal(out, x[:2])

    def test_filter_start_remove(self):
        x = self.make_tensor()
        f = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.START, keep=False
        )
        out = f.filter(x)
        assert out.shape[0] == 3
        assert torch.equal(out, x[2:])

    def test_filter_end_keep(self):
        x = self.make_tensor()
        f = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.END, keep=True
        )
        out = f.filter(x)
        assert out.shape[0] == 2
        assert torch.equal(out, x[-2:])

    def test_filter_end_remove(self):
        x = self.make_tensor()
        f = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.END, keep=False
        )
        out = f.filter(x)
        assert out.shape[0] == 3
        assert torch.equal(out, x[:-2])

    def test_filter_random_keep(self):
        x = self.make_tensor()
        generator = torch.Generator().manual_seed(42)
        f = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=True,
            generator=generator,
        )
        out = f.filter(x)
        assert out.shape[0] == 2
        for row in out:
            assert any(torch.equal(row, r) for r in x)

    def test_filter_random_remove(self):
        x = self.make_tensor()
        generator = torch.Generator().manual_seed(42)
        f = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=False,
            generator=generator,
        )
        out = f.filter(x)
        assert out.shape[0] == 3
        for row in out:
            assert any(torch.equal(row, r) for r in x)

    def test_filter_tensor_dict(self):
        x = self.make_tensor()
        d = {"a": x.clone(), "b": x.clone() + 100}
        f = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.START, keep=True
        )
        out = f.filter_tensors(d)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"a", "b"}
        assert torch.equal(out["a"], x[:2])
        assert torch.equal(out["b"], x[:2] + 100)

    def test_filter_random_keep_tensor_dict(self):
        x = self.make_tensor()
        d = {"a": x.clone(), "b": x.clone()}
        generator = torch.Generator().manual_seed(123)
        f = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=True,
            generator=generator,
        )
        out = f.filter_tensors(d)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"a", "b"}
        for tensor in out.values():
            assert tensor.shape[0] == 2
            for row in tensor:
                assert any(torch.equal(row, r) for r in x)

    @pytest.mark.parametrize("filter_location", list(FilterLocation))
    def test_generator_state_none_when_filter_has_no_generator(self, filter_location):
        f = Filter2DWithCount(
            filter_count=2, filter_location=filter_location, keep=True
        )
        assert f.generator_state is None

    def test_generator_state_roundtrip_restores_selection(self):
        x = self.make_tensor()
        f = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=True,
            generator=torch.Generator().manual_seed(7),
        )
        state = f.generator_state
        assert state is not None
        first = f.filter(x)
        assert f.generator_state is not None
        assert not torch.equal(f.generator_state, state)
        f.update_generator_state(state)
        assert torch.equal(f.filter(x), first)

    def test_update_generator_state_installs_generator_when_missing(self):
        x = self.make_tensor()
        state = torch.Generator().manual_seed(99).get_state()
        f = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=True,
        )
        f.update_generator_state(state)
        seeded = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=True,
            generator=torch.Generator().manual_seed(99),
        )
        assert torch.equal(f.filter(x), seeded.filter(x))

    def test_invalid_filter_count(self):
        with pytest.raises(ValueError):
            Filter2DWithCount(filter_count=0)

    def test_non_2d_input(self):
        x = torch.arange(10)
        f = Filter2DWithCount(filter_count=1)
        with pytest.raises(ValueError):
            f.filter(x)
        d = {"a": torch.arange(10)}
        with pytest.raises(ValueError):
            f.filter_tensors(d)

    def test_inconsistent_batch_size_dict(self):
        x = self.make_tensor()
        d = {"a": x, "b": x[:3]}
        f = Filter2DWithCount(filter_count=2)
        with pytest.raises(ValueError):
            f.filter_tensors(d)

    def test_filter_count_greater_than_rows(self):
        x = self.make_tensor()
        # filter_count > number of rows
        f = Filter2DWithCount(
            filter_count=10, filter_location=FilterLocation.START, keep=True
        )
        out = f.filter(x)
        assert (out == x).all()

    def test_dict_output_keys_and_shapes(self):
        x = self.make_tensor()
        d = {"a": x, "b": x + 1}
        f = Filter2DWithCount(
            filter_count=2, filter_location=FilterLocation.START, keep=True
        )
        out = f.filter_tensors(d)
        assert set(out.keys()) == {"a", "b"}
        assert out["a"].shape == (2, 3)
        assert out["b"].shape == (2, 3)


class DummyDataset:
    def __init__(self, dataset_len: int = 2):
        self.dataset_len = dataset_len

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, idx):
        return {"embeddings": torch.zeros(3, 8, 8), "idx": idx, "label": "dummy"}


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestGoldVectorizer:
    def test_multilabel_expansion_keeps_labels_with_their_sample(self):
        source = [
            {"idx": i, "embeddings": torch.ones(4, 3), "label": labels}
            for i, labels in enumerate([["a", "b"], ["b", "c"]])
        ]
        doer = GoldVectorizer(
            "unit_test.multilabel",
            GoldTensorVectorizationTool(),
            label_key="label",
            batch_size=2,
        )
        rows = doer.vectorize_in_table(source).collect()
        assert (
            sorted((row["idx"], row["label"]) for row in rows)
            == [(0, "a")] * 3 + [(0, "b")] * 3 + [(1, "b")] * 3 + [(1, "c")] * 3
        )

    def test_vectorize_in_table_from_dataset(self):
        doer = GoldVectorizer("unit_test.vectors", GoldTensorVectorizationTool())
        source = DummyDataset()
        empty = doer.vectorize_in_table(source, restrict_to=set())
        assert empty.count() == 0
        assert set(empty.columns()) == {"idx", "idx_vector", "vectorized"}
        assert list(doer.vectorize_in_dataset(source, restrict_to={99})) == []
        rows = list(doer.vectorize_in_dataset(source))
        assert len(rows) == 128
        assert {r["idx_vector"] for r in rows} == set(range(128))
        assert all(r["vectorized"].shape == (3,) for r in rows)

    def test_resume_expansion_with_restriction(self):
        source = pxt.create_table(
            "unit_test.source",
            source=[
                {
                    "idx": i,
                    "embeddings": np.arange(6, dtype=np.float32).reshape(2, 3) + i,
                }
                for i in [3, 7, 9]
            ],
        )
        doer = GoldVectorizer(
            "unit_test.vectors", GoldTensorVectorizationTool(), result_key="features"
        )
        table = doer.vectorize_in_table(source, restrict_to={7})
        assert table.count() == 3
        table.where(table.idx_vector == 1).update({"features": None})
        table.where(table.idx_vector == 2).update(
            {"features": np.zeros(2, dtype=np.float32)}
        )
        doer.vectorize_in_table(source, restrict_to={99})
        assert table.where(table.idx_vector == 1).collect()[0]["features"] is None
        doer.batch_size = 3
        dataset = doer.vectorize_in_dataset(source)
        rows = list(dataset)
        assert len(rows) == 9
        assert {r["idx_vector"] for r in rows} == set(range(9))
        assert {r["idx"] for r in rows if r["idx_vector"] < 3} == {7}
        for row in rows:
            if row["idx_vector"] == 2:
                np.testing.assert_array_equal(row["features"], [0, 0])
                continue
            offset = row["idx_vector"] % 3
            np.testing.assert_array_equal(
                row["features"], np.array([offset, offset + 3]) + row["idx"]
            )

    @pytest.mark.parametrize(
        "options,expected",
        [
            pytest.param({}, ["background", "background", "foreground"], id="separate"),
            pytest.param(
                {"merge_multilabels": True}, ["background_foreground"] * 3, id="merged"
            ),
            pytest.param(
                {"exclude_full_zero_target": True}, ["foreground"], id="nonzero"
            ),
            pytest.param(
                {"exclude_labels": {"background"}}, ["foreground"], id="exclude-label"
            ),
        ],
    )
    def test_target_labels_stay_aligned_with_vectors(self, options, expected):
        source = [
            {
                "idx": idx,
                "embeddings": torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                "target": torch.tensor([[25.0, 0.0, 0.0], [25.0, 0.0, 0.0]]),
            }
            for idx in (7, 9)
        ]
        doer = GoldVectorizer(
            "unit_test.vectors",
            GoldTensorVectorizationTool(),
            target_to_label={(0, 0): "background", (25, 25): "foreground"},
            label_key="label",
            to_keep_schema={"label": pxt.String},
            batch_size=2,
            **options,
        )
        rows = doer.vectorize_in_table(source).collect()
        for idx in (7, 9):
            assert sorted(row["label"] for row in rows if row["idx"] == idx) == expected
        assert sum(row["vectorized"][0] for row in rows) == 2
        for row in rows:
            if row["label"] == "foreground":
                np.testing.assert_array_equal(row["vectorized"], [1.0, 1.0])


@pytest.fixture
def vectorized():
    vectors = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    batch_indices = torch.tensor([0, 0, 1, 1])
    return Vectorized(vectors=vectors, batch_indices=batch_indices)


@pytest.fixture
def batch():
    target = torch.zeros(2, 1, 3)
    target[0, 0, 0] = 1
    target[1, 0, 0] = 1
    return {
        "idx": list(range(2)),
        "label": ["a", "b"],
        "data": torch.zeros(2, 3, 3),
        "target": target,
    }


class TestUnwrapVectorsInBatch:
    def test_simple_usage(self, vectorized, batch):
        result = unwrap_vectors_in_batch(vectorized, "vectorized", batch)
        vectors = result["vectorized"]
        assert (vectors[0] == torch.tensor([0, 1, 2, 3, 4])).all()
        assert (vectors[1] == torch.tensor([5, 6, 7, 8, 9])).all()
        assert (vectors[2] == torch.tensor([10, 11, 12, 13, 14])).all()
        assert (vectors[3] == torch.tensor([15, 16, 17, 18, 19])).all()
        assert result["idx"] == [0, 0, 1, 1]
        assert result["idx_vector"] == [0, 1, 2, 3]

    def test_to_keep_adds_keys(self, vectorized, batch):
        result = unwrap_vectors_in_batch(
            vectorized, "vectorized", batch, to_keep=["label"]
        )
        assert "label" in result
        assert result["label"] == ["a", "a", "b", "b"]

    def test_custom_vectorized_key(self, vectorized, batch):
        result = unwrap_vectors_in_batch(vectorized, "embeddings", batch)
        assert "embeddings" in result
        assert "vectorized" not in result

    def test_with_start(self, vectorized, batch):
        result = unwrap_vectors_in_batch(vectorized, "vectorized", batch, starts=100)
        assert result["idx_vector"] == [100, 101, 102, 103]

    def test_with_idx_as_tensor(self, vectorized, batch):
        batch["idx"] = torch.tensor(batch["idx"])
        result = unwrap_vectors_in_batch(vectorized, "vectorized", batch, starts=100)
        assert result["idx_vector"] == [100, 101, 102, 103]


@pytest.fixture
def vectorizer() -> GoldTensorVectorizationTool:
    return GoldTensorVectorizationTool(channel_pos=2)


class TestVectorizeAndUnwrapInBatch:
    def test_simple_usage(self, batch, vectorizer):
        result = vectorize_and_unwrap_in_batch(
            batch=batch,
            vectorizer=vectorizer,
            data_key="data",
            vectorized_key="vectorized",
            target_key=None,
        )
        assert set(result.keys()) == {"idx", "vectorized", "idx_vector"}
        assert result["idx"] == [0, 0, 0, 1, 1, 1]
        assert result["idx_vector"] == [
            0,
            1,
            2,
            3,
            4,
            5,
        ]
        vectors = result["vectorized"]
        assert len(vectors) == 6
        for i in range(6):
            assert (vectors[i] == torch.zeros(3)).all()

    def test_with_multilabel(self, batch, vectorizer):
        batch["label"] = [["a", "b"], ["c", "d"]]

        result = vectorize_and_unwrap_in_batch(
            batch=batch,
            vectorizer=vectorizer,
            data_key="data",
            vectorized_key="vectorized",
            target_key=None,
            label_key="label",
            to_keep=["label"],
        )
        assert set(result.keys()) == {"idx", "vectorized", "idx_vector", "label"}
        assert result["idx"] == [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        assert result["idx_vector"] == list(range(12))
        vectors = result["vectorized"]
        assert len(vectors) == 12
        for i in range(12):
            assert (vectors[i] == torch.zeros(3)).all()
        assert result["label"] == [
            "a",
            "a",
            "a",
            "b",
            "b",
            "b",
            "c",
            "c",
            "c",
            "d",
            "d",
            "d",
        ]

    def test_with_start(self, batch, vectorizer):
        result = vectorize_and_unwrap_in_batch(
            batch=batch,
            vectorizer=vectorizer,
            data_key="data",
            vectorized_key="vectorized",
            target_key=None,
            starts=100,
        )
        assert result["idx_vector"] == [100, 101, 102, 103, 104, 105]

    def test_with_missing_target_key(self, batch, vectorizer):
        result = vectorize_and_unwrap_in_batch(
            batch=batch,
            vectorizer=vectorizer,
            data_key="data",
            vectorized_key="vectorized",
            target_key="missing_key",
        )
        vectors = result["vectorized"]
        assert len(vectors) == 6

    def test_with_existing_target_key(self, batch, vectorizer):
        result = vectorize_and_unwrap_in_batch(
            batch=batch,
            vectorizer=vectorizer,
            data_key="data",
            vectorized_key="vectorized",
            target_key="target",
        )
        vectors = result["vectorized"]
        assert len(vectors) == 2


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestEstimateComputationTime:
    def test_estimate_preserves_random_filter_selection(self):
        def make_tool() -> GoldTensorVectorizationTool:
            return GoldTensorVectorizationTool(
                random=Filter2DWithCount(
                    filter_count=2,
                    filter_location=FilterLocation.RANDOM,
                    keep=True,
                    generator=torch.Generator().manual_seed(123),
                )
            )

        x = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
        expected = make_tool().vectorize(x).vectors

        tool = make_tool()
        assert tool.random is not None
        state_before = tool.random.generator_state
        gv = GoldVectorizer(
            table_path="unit_test.vectorize_estimate_rng",
            vectorizer=tool,
            batch_size=2,
            estimation_time_batch_count=2,
        )

        estimate = gv.estimate_computation_time(DummyDataset(dataset_len=6))

        assert estimate is not None
        assert state_before is not None
        assert torch.equal(tool.random.generator_state, state_before)
        assert torch.equal(tool.vectorize(x).vectors, expected)

    def test_estimate_restores_random_filter_state_when_iteration_fails(self):
        random_filter = Filter2DWithCount(
            filter_count=2,
            filter_location=FilterLocation.RANDOM,
            keep=True,
            generator=torch.Generator().manual_seed(5),
        )
        state_before = random_filter.generator_state

        class FailingDataset(DummyDataset):
            def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int | str]:
                if idx >= 2:
                    raise RuntimeError("boom")
                return super().__getitem__(idx)

        gv = GoldVectorizer(
            table_path="unit_test.vectorize_estimate_rng_fail",
            vectorizer=GoldTensorVectorizationTool(random=random_filter),
            batch_size=2,
            estimation_time_batch_count=2,
        )

        with pytest.raises(RuntimeError, match="boom"):
            gv.estimate_computation_time(FailingDataset(dataset_len=6))

        assert state_before is not None
        assert torch.equal(random_filter.generator_state, state_before)
