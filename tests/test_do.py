from functools import partial
from unittest.mock import Mock

import numpy as np

import pixeltable as pxt
import pytest
import torch

from goldener.analyze import GoldHardPredictionAnalysisTool, GoldPredictionAnalyzer
from goldener.clusterize import GoldClusterizer, GoldRandomClusteringTool
from goldener.describe import GoldDescriptor
from goldener.do import GoldDoer, GoldDoerFromVectors, GoldDoerWithTable
from goldener.embed import GoldTorchEmbeddingTool, GoldTorchEmbeddingToolConfig
from goldener.labelize import GoldKnnLabelPredictionTool, GoldLabelPredictor
from goldener.novelty import GoldNearestNeighborNoveltyScoringTool, GoldNoveltyScorer
from goldener.select import GoldGreedyKCenterSelectionTool, GoldSelector
from goldener.torch_utils import collate_keeping_sequences_as_sequences
from goldener.utils import ValidateBatchedTensorOptions
from goldener.vectorize import GoldTensorVectorizationTool, GoldVectorizer
from goldener.weigh import GoldDensityWeigher


@pytest.fixture(
    params=[
        GoldDoer,
        GoldDescriptor,
        GoldSelector,
        GoldClusterizer,
        GoldVectorizer,
        GoldNoveltyScorer,
        GoldDensityWeigher,
        GoldLabelPredictor,
        GoldPredictionAnalyzer,
    ],
    ids=lambda cls: cls.__name__,
)
def make_doer(request):
    if request.param is GoldDoer:
        return GoldDoer
    return _table_doer(request.param)


def _table_doer(cls):
    kwargs = {"table_path": "unit_test.doer"}
    if cls is GoldDescriptor:
        kwargs["embedder"] = GoldTorchEmbeddingTool(
            GoldTorchEmbeddingToolConfig(model=torch.nn.Identity())
        )
        kwargs["device"] = torch.device("cpu")
    elif cls is GoldClusterizer:
        kwargs["clustering_tool"] = GoldRandomClusteringTool()
    elif cls is GoldVectorizer:
        kwargs["vectorizer"] = GoldTensorVectorizationTool()
    elif cls is GoldNoveltyScorer:
        kwargs["scorer"] = GoldNearestNeighborNoveltyScoringTool()
    elif cls is GoldSelector:
        kwargs["selection_tool"] = GoldGreedyKCenterSelectionTool(device="cpu")
    elif cls is GoldLabelPredictor:
        kwargs["predictor"] = GoldKnnLabelPredictionTool()
    elif cls is GoldPredictionAnalyzer:
        kwargs["analyzer"] = GoldHardPredictionAnalysisTool()
    return partial(cls, **kwargs)


def test_defaults_and_distribution_support(make_doer):
    doer = make_doer()

    assert isinstance(doer, GoldDoer)
    assert doer.allow_existing is True
    assert doer.drop_table is False
    assert doer.max_batches is None
    if isinstance(doer, GoldDoerFromVectors):
        assert {"idx", "idx_vector", doer.vectorized_key} <= doer.required_source_keys
    if isinstance(doer, GoldDoerWithTable):
        assert doer.include_tensors_in_table is False
        assert doer.distribute is False
        with pytest.raises(NotImplementedError, match="Distributed"):
            make_doer(distribute=True)
        with pytest.raises(NotImplementedError, match="Distributed"):
            doer.distribute = True
        assert doer.distribute is False
        assert doer.collate_fn is collate_keeping_sequences_as_sequences
        assert doer.to_keep_schema is None
        assert doer.min_pxt_insert_size == 100
        assert doer.batch_size == 1
        assert doer.num_workers == 0
        assert doer.table_path == "unit_test.doer"
        assert doer.label_key is None
        assert set(doer._MINIMAL_SOURCE_GOLD_SCHEMA) <= doer.required_source_keys
        assert doer.result_key in doer.required_intermediary_keys
        assert doer.result_key not in doer.required_source_keys


def test_custom_settings(make_doer):
    def collate_fn(batch):
        return batch

    schema = {"label": pxt.String}
    kwargs = {"allow_existing": False, "drop_table": True, "max_batches": 3}
    if make_doer is not GoldDoer:
        kwargs.update(
            result_key="custom_result",
            collate_fn=collate_fn,
            to_keep_schema=schema,
            min_pxt_insert_size=10,
            batch_size=4,
            num_workers=2,
        )
        cls = make_doer.func
        if cls is not GoldLabelPredictor:
            kwargs["label_key"] = "labels"
        if cls is not GoldVectorizer:
            kwargs["include_tensors_in_table"] = True
        if cls in (GoldDescriptor, GoldVectorizer):
            kwargs["estimation_time_batch_count"] = 7
        if issubclass(cls, GoldDoerFromVectors):
            kwargs.update(vectorized_key="features", chunk=13)
            if cls not in (GoldLabelPredictor, GoldNoveltyScorer):
                kwargs["random_state"] = 42

    doer = make_doer(**kwargs)

    for name, expected in kwargs.items():
        actual = getattr(doer, name)
        if name in ("collate_fn", "to_keep_schema") or isinstance(expected, bool):
            assert actual is expected, name
        else:
            assert actual == expected, name
    if isinstance(doer, GoldDoerWithTable):
        assert doer.table_path == "unit_test.doer"
        if isinstance(doer, GoldLabelPredictor):
            assert doer.label_key is None


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "3"])
def test_max_batches_rejects_invalid_values(make_doer, value):
    with pytest.raises(ValueError, match="max_batches must be a positive integer"):
        make_doer(max_batches=value)


class _DoerWithKeys(GoldDoerWithTable):
    def __init__(
        self,
        data_key: str | None = "data",
        target_key: str | None = "target",
        result_key: str = "result",
        **kwargs,
    ) -> None:
        self.data_key = data_key
        self.target_key = target_key
        self.processed: list[int] = []
        super().__init__(table_path="unit_test.doer", result_key=result_key, **kwargs)

    @property
    def tensors_specification(self):
        return {
            key: ValidateBatchedTensorOptions(dim=2)
            for key in (self.data_key, self.target_key)
            if key is not None
        }

    def _compute_from_batch(self, batch, start_idx):
        self.processed.extend(batch["idx"].tolist())
        batch[self.result_key] = batch[self.data_key].sum(dim=1)
        return batch, start_idx


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param(
            {"label_key": "idx"},
            r"label_key='idx' collides with the identity column 'idx'",
            id="key_is_identity",
        ),
        pytest.param(
            {"data_key": "a", "result_key": "a", "target_key": "b", "label_key": "b"},
            r"share the same column name: 'a' \(data_key, result_key\); "
            r"'b' \(target_key, label_key\)",
            id="all_duplicates_reported",
        ),
        pytest.param(
            {"to_keep_schema": {"idx": pxt.Int, "label": pxt.String}},
            r"cannot redefine the identity columns \['idx'\]",
            id="kept_identity",
        ),
        pytest.param(
            {"result_key": "idx_vector"},
            r"result_key='idx_vector' collides with the identity column "
            r"'idx_vector'\.",
            id="reserved_idx_vector_merged_with_schema",
        ),
        pytest.param(
            {"label_key": "idx_vector"},
            r"label_key='idx_vector' collides with the identity column "
            r"'idx_vector'\.",
            id="reserved_label_key_assigned_by_table_doer",
        ),
        pytest.param(
            {"to_keep_schema": {"idx_vector": pxt.Int, "label": pxt.String}},
            r"cannot redefine the identity columns \['idx_vector'\]",
            id="kept_reserved_idx_vector",
        ),
    ],
)
def test_rejects_column_name_collisions(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _DoerWithKeys(**kwargs)


def test_accepts_kept_column_named_after_key_and_unset_keys():
    doer = _DoerWithKeys(
        target_key=None,
        label_key="label",
        to_keep_schema={"label": pxt.String},
    )

    assert doer.label_key == "label"


def test_plain_doer_accepts_index_names():
    class _PlainDoer(GoldDoer):
        def __init__(self, data_key: str) -> None:
            self.data_key = data_key
            super().__init__()

    for value in ("idx", "idx_vector"):
        plain = _PlainDoer(value)
        assert plain.data_key == value
    assert not hasattr(GoldDoer, "_GOLD_INDEX_KEYS")
    assert not hasattr(GoldDoer, "key_attributes")
    assert not hasattr(GoldDoer, "identity_column_names")


def test_table_doer_merges_reserved_keys_with_schema():
    assert GoldDoerWithTable._GOLD_INDEX_KEYS == frozenset({"idx", "idx_vector"})
    doer = _DoerWithKeys()
    assert doer.identity_column_names == {"idx", "idx_vector"}


_vector_doer = partial(
    GoldDoerFromVectors,
    table_path="unit_test.vectors",
    result_key="score",
    vectorized_key="features",
)


@pytest.fixture
def samples():
    return [
        {
            "idx": i,
            "data": torch.tensor([float(i), 1.0]),
            "target": torch.tensor([float(i)]),
        }
        for i in (4, 8, 15, 16, 23)
    ]


@pytest.fixture
def vectors():
    return [
        {"idx": sample, "idx_vector": vector, "features": torch.tensor([float(vector)])}
        for sample, vector in [(4, 91), (4, 14), (8, 63), (9, 77)]
    ]


def _source(rows, as_table):
    if not as_table:
        return rows
    return pxt.create_table(
        "unit_test.source",
        source=[
            {
                key: value.numpy() if isinstance(value, torch.Tensor) else value
                for key, value in row.items()
            }
            for row in rows
        ],
    )


class TestGoldDoerWithTable:
    @pytest.mark.parametrize(
        "key, value, constraint",
        [
            ("min_pxt_insert_size", 0, "positive"),
            ("min_pxt_insert_size", -1, "positive"),
            ("min_pxt_insert_size", 1.5, "positive"),
            ("min_pxt_insert_size", True, "positive"),
            ("batch_size", 0, "positive"),
            ("batch_size", -1, "positive"),
            ("batch_size", True, "positive"),
            ("estimation_time_batch_count", 1.5, "positive"),
            ("num_workers", -1, "nonnegative"),
            ("num_workers", 1.5, "nonnegative"),
            ("num_workers", True, "nonnegative"),
        ],
    )
    def test_invalid_limits(self, key, value, constraint):
        with pytest.raises(ValueError, match=f"{key} must be a {constraint} integer"):
            _DoerWithKeys(**{key: value})

    @pytest.mark.parametrize(
        "row, match",
        [
            (None, "Sample must be a dictionary"),
            ({"idx": 1}, "required column data"),
            ({"data": torch.ones(1)}, "required column idx"),
            ({"idx": -1, "data": torch.ones(1)}, "idx must contain only nonnegative"),
            ({"idx": 1.5, "data": torch.ones(1)}, "idx must be a 1D integer"),
            ({"idx": 1, "data": torch.ones(1, 1)}, "data must be a 2D floating"),
        ],
    )
    def test_invalid_samples(self, row, match):
        with pytest.raises(ValueError, match=match):
            _DoerWithKeys(target_key=None).estimate_computation_time([row])

    @pytest.mark.parametrize(
        "as_table, insert_size",
        [(False, 1), (True, 100)],
        ids=["dataset-immediate", "table-buffered"],
    )
    def test_resume_only_computes_new_ids(
        self, pxt_unit_test_dir, samples, as_table, insert_size
    ):
        if as_table:
            for i, sample in enumerate(samples):
                sample["unused"] = i if i % 2 == 0 else None
        source = _source(samples, as_table)
        doer = _DoerWithKeys(
            batch_size=2, min_pxt_insert_size=insert_size, max_batches=2
        )
        table = doer.stage_source(
            source, restrict_to={4, 15, 23}, restriction_idx_key="idx"
        )
        assert doer.processed == [4, 15]
        assert set(table.columns()) == {"idx", "result"}
        doer.stage_source(source, restriction_idx_key="idx")
        assert doer.processed == [4, 15, 8, 16]
        doer.max_batches = None
        for _ in range(2):
            doer.stage_source(source, restriction_idx_key="idx")
        assert doer.processed == [4, 15, 8, 16, 23]
        assert {r["idx"]: r["result"] for r in table.collect()} == {
            r["idx"]: r["idx"] + 1 for r in samples
        }

    def test_interruption_replays_buffered_rows_but_skips_committed_rows(
        self, pxt_unit_test_dir, samples
    ):
        def interrupt_on_fourth_sample(rows):
            if rows[0]["idx"] == 16:
                raise RuntimeError("interrupted during collation")
            return collate_keeping_sequences_as_sequences(rows)

        first = _DoerWithKeys(
            min_pxt_insert_size=2, collate_fn=interrupt_on_fourth_sample
        )
        with pytest.raises(RuntimeError, match="interrupted during collation"):
            first.stage_source(samples, restriction_idx_key="idx")

        assert first.processed == [4, 8, 15]
        table = pxt.get_table(first.table_path)
        assert {row["idx"] for row in table.collect()} == {4, 8}

        resumed = _DoerWithKeys(min_pxt_insert_size=2)
        resumed.stage_source(samples, restriction_idx_key="idx")
        assert resumed.processed == [15, 16, 23]
        assert sorted((row["idx"], row["result"]) for row in table.collect()) == [
            (4, 5),
            (8, 9),
            (15, 16),
            (16, 17),
            (23, 24),
        ]

    @pytest.mark.parametrize(
        "key,match",
        [("idx_vector", "restriction_idx_key"), ("idx", "No rows were processed")],
    )
    def test_invalid_key_or_empty_source_creates_no_table(
        self, pxt_unit_test_dir, key, match
    ):
        doer = _DoerWithKeys()
        with pytest.raises(ValueError, match=match):
            doer.stage_source([], restriction_idx_key=key)
        assert pxt.get_table(doer.table_path, if_not_exists="ignore") is None

    def test_repairs_only_missing_cells(self, pxt_unit_test_dir, samples):
        doer = _DoerWithKeys(include_tensors_in_table=True, batch_size=3)
        table = doer.stage_source(samples, restriction_idx_key="idx")
        table.where(table.idx == 4).update({"data": None})
        table.where(table.idx == 8).update({"target": None})
        samples[0]["target"].zero_()
        samples[1]["data"].zero_()
        doer.processed.clear()
        doer.stage_source(samples, restriction_idx_key="idx")
        assert doer.processed == [4, 8]
        for row in table.collect():
            idx = row["idx"]
            np.testing.assert_array_equal(row["data"], [idx, 1])
            np.testing.assert_array_equal(row["target"], [idx])
            assert row["result"] == idx + 1

    @pytest.mark.parametrize(
        "as_table, prefix, remaining",
        [(False, None, 3), (True, 1, 2), (False, 3, 0)],
        ids=["fresh", "partial", "complete"],
    )
    def test_estimate_counts_remaining_batches_without_writing(
        self, pxt_unit_test_dir, samples, monkeypatch, as_table, prefix, remaining
    ):
        doer = _DoerWithKeys(
            batch_size=2, estimation_time_batch_count=2, max_batches=prefix
        )
        source = _source(samples, as_table)
        if prefix is not None:
            doer.stage_source(source, restriction_idx_key="idx")
        doer.processed.clear()
        monkeypatch.setattr(
            "goldener.do.time", Mock(perf_counter=Mock(side_effect=[0.0, 4.0]))
        )
        assert doer.estimate_computation_time(source) == 2 * remaining
        assert doer.processed == [4, 8, 15, 16]
        table = pxt.get_table(doer.table_path, if_not_exists="ignore")
        if prefix is None:
            assert table is None
        else:
            assert table.count() == min(2 * prefix, len(samples))

    def test_estimate_empty_and_unsized(self, samples, caplog):
        class Stream(torch.utils.data.IterableDataset):
            def __iter__(self):
                return iter(samples)

        doer = _DoerWithKeys(estimation_time_batch_count=1)
        assert doer.estimate_computation_time([]) is None
        with caplog.at_level("INFO"):
            assert doer.estimate_computation_time(Stream()) is None
        assert "average computation time per batch" in caplog.text
        assert doer.processed == [4]


class TestGoldDoerFromVectors:
    @pytest.mark.parametrize(
        "options,match",
        [
            ({"chunk": 0}, "chunk must be a positive integer"),
            ({"random_state": -1}, "random_state must be a nonnegative integer"),
            ({"vectorized_key": "idx_vector"}, "collides with the identity column"),
            ({"result_key": "features"}, "share the same column name"),
        ],
    )
    def test_invalid_configuration(self, options, match):
        with pytest.raises(ValueError, match=match):
            _vector_doer(**options)

    def test_estimation_is_unsupported(self, vectors):
        with pytest.raises(NotImplementedError, match="estimate_computation_time"):
            _vector_doer().estimate_computation_time(vectors)

    @pytest.mark.parametrize(
        "as_table,missing",
        [(True, "idx"), (False, "idx_vector"), (True, "features"), (False, "tags")],
    )
    def test_required_source_columns(
        self, pxt_unit_test_dir, vectors, as_table, missing
    ):
        row = {**vectors[0], "tags": "cat"}
        del row[missing]
        with pytest.raises(ValueError, match=f"required column {missing}"):
            _vector_doer(label_key="tags").stage_source(_source([row], as_table))

    @pytest.mark.parametrize(
        "key,values,match",
        [
            ("idx_vector", [3.5, 5.0], "1D integer"),
            ("idx_vector", [3], "one entry per row"),
            ("features", torch.ones(1, 2), "one entry per row"),
        ],
    )
    def test_malformed_custom_collation(
        self, pxt_unit_test_dir, vectors, key, values, match
    ):
        def collate(rows):
            return {**collate_keeping_sequences_as_sequences(rows), key: values}

        with pytest.raises(ValueError, match=f"{key} must.*{match}"):
            _vector_doer(batch_size=2, collate_fn=collate).stage_source(vectors)

    @pytest.mark.parametrize(
        "as_table,include",
        [(False, False), (True, False), (True, True)],
        ids=["dataset", "reference", "copy"],
    )
    def test_tensor_retention_and_collation(
        self, pxt_unit_test_dir, vectors, as_table, include
    ):
        for row in vectors:
            row["metadata"] = torch.tensor([row["idx"], row["idx_vector"]])
            row["tags"] = ["a", "b"] if row["idx"] == 4 else ["c"]
            if not as_table:
                row["features"] = row["features"].bfloat16()
        collate = Mock(wraps=collate_keeping_sequences_as_sequences)
        doer = _vector_doer(
            batch_size=3,
            include_tensors_in_table=include,
            collate_fn=collate,
            label_key="tags",
            to_keep_schema={"tags": pxt.Json, "metadata": pxt.Array[(2,), pxt.Int]},
        )
        table = doer.stage_source(_source(vectors, as_table))
        assert collate.call_count == 2
        assert doer.include_tensors_in_table is include
        stored = not as_table or include
        assert ("features" in table.columns()) is stored
        assert table.count() == len(vectors)
        for row in table.collect():
            assert row["score"] is None
            np.testing.assert_array_equal(
                row["metadata"], [row["idx"], row["idx_vector"]]
            )
            assert row["tags"] == (["a", "b"] if row["idx"] == 4 else ["c"])
            if stored:
                assert row["features"].dtype == np.float32
                np.testing.assert_array_equal(row["features"], [row["idx_vector"]])

    @pytest.mark.parametrize(
        "cls, value, match",
        [
            (GoldDoerFromVectors, torch.tensor(1.0), "2D floating"),
            (GoldClusterizer, torch.ones(1, 2), "2D floating"),
            (GoldSelector, torch.ones(1, 2), "2D floating"),
            (GoldDoerFromVectors, torch.tensor([1]), "floating"),
            (GoldDoerFromVectors, torch.tensor([float("inf")]), "finite"),
            (GoldDoerFromVectors, torch.empty(0), "positive length"),
        ],
    )
    def test_invalid_vector_restores_retention(
        self, pxt_unit_test_dir, vectors, cls, value, match
    ):
        doer = (
            _vector_doer()
            if cls is GoldDoerFromVectors
            else _table_doer(cls)(vectorized_key="features")
        )
        with pytest.raises(ValueError, match=match):
            doer.stage_source([{**vectors[0], "features": value}])
        assert not doer.include_tensors_in_table
        assert pxt.get_table(doer.table_path, if_not_exists="ignore") is None

    @pytest.mark.parametrize(
        "batch_size,as_table,resume",
        [(2, False, False), (1, False, False), (2, True, True)],
        ids=["within-batch", "across-batches", "completed-table-id"],
    )
    def test_duplicate_vector_ids(
        self, pxt_unit_test_dir, vectors, batch_size, as_table, resume
    ):
        doer = _vector_doer(batch_size=batch_size)
        if resume:
            doer.stage_source(vectors[:1])
        vectors[1]["idx_vector"] = vectors[0]["idx_vector"]
        with pytest.raises(ValueError, match="Duplicate idx_vector"):
            doer.stage_source(_source(vectors, as_table))

    @pytest.mark.parametrize(
        "key,ids,selected", [("idx", {4}, {91, 14}), ("idx_vector", {14}, {14})]
    )
    def test_restrictions_and_missing_column_repair(
        self, pxt_unit_test_dir, vectors, key, ids, selected
    ):
        source = _source(vectors, True)
        doer = _vector_doer(batch_size=2)
        table = doer.stage_source(source, restrict_to=ids, restriction_idx_key=key)
        assert {row["idx_vector"] for row in table.collect()} == selected
        doer.stage_source(source)
        table.update({"score": 5.0})
        doer.include_tensors_in_table = True
        doer.batch_size = 1
        doer.max_batches = 1
        with pytest.raises(
            ValueError, match=r"Missing inputs cannot be filled: \[14\]"
        ):
            doer.stage_source(vectors, restrict_to=ids, restriction_idx_key=key)
        assert {
            row["idx_vector"] for row in table.collect() if row["features"] is not None
        } == selected - {14}

        doer.max_batches = 2
        doer.stage_source(source, restrict_to=ids, restriction_idx_key=key)
        doer.max_batches = None
        doer.stage_source(source, restrict_to=set())
        for row in table.collect():
            assert (row["features"] is not None) == (row["idx_vector"] in selected)
            assert row["score"] == 5.0
        table.where(table.idx_vector == 14).update({"features": None})
        source.delete(source.idx_vector == 14)
        with pytest.raises(
            ValueError, match=r"Missing inputs cannot be filled: \[14\]"
        ):
            doer.stage_source(source, restrict_to=ids, restriction_idx_key=key)
        doer.stage_source(vectors)
        assert table.count() == 4
        for row in table.collect():
            np.testing.assert_array_equal(row["features"], [row["idx_vector"]])

    @pytest.mark.parametrize(
        "primary_key,omit,allow,match",
        [
            ("idx_vector", None, False, "already exists.*allow_existing"),
            ("idx", None, True, "primary keys.*idx_vector"),
            ("idx_vector", "idx", True, "missing required keys.*idx"),
            ("idx_vector", "score", True, "missing required keys.*score"),
            ("idx_vector", None, True, "vector column has an incompatible shape"),
        ],
    )
    def test_incompatible_table(
        self, pxt_unit_test_dir, primary_key, omit, allow, match
    ):
        doer = _vector_doer(allow_existing=allow)
        row = {"idx": 0, "idx_vector": 1, "features": 1.0, "score": 0.0}
        if omit:
            del row[omit]
        pxt.create_table(doer.table_path, source=[row], primary_key=primary_key)
        with pytest.raises(ValueError, match=match):
            doer.stage_source([])
