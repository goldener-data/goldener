from functools import partial

import numpy as np
import pixeltable as pxt
import pytest
import torch
from torch.utils.data import Subset

from goldener.analyze import GoldHardPredictionAnalysisTool, GoldPredictionAnalyzer
from goldener.clusterize import GoldClusterizer, GoldRandomClusteringTool
from goldener.describe import GoldDescriptor
from goldener.do import GoldDoer, GoldDoerWithTable
from goldener.embed import GoldTorchEmbeddingTool, GoldTorchEmbeddingToolConfig
from goldener.labelize import GoldKnnLabelPredictionTool, GoldLabelPredictor
from goldener.novelty import GoldNearestNeighborNoveltyScoringTool, GoldNoveltyScorer
from goldener.select import GoldGreedyKCenterSelectionTool, GoldSelector
from goldener.torch_utils import UniqueDataset, collate_keeping_sequences_as_sequences
from goldener.vectorize import GoldTensorVectorizationTool, GoldVectorizer
from goldener.weigh import GoldDensityWeigher


@pytest.fixture(
    params=[
        GoldDoer,
        GoldDoerWithTable,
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


def test_defaults(make_doer):
    doer = make_doer()

    assert isinstance(doer, GoldDoer)
    assert doer.allow_existing is True
    assert doer.drop_table is False
    assert doer.max_batches is None
    if isinstance(
        doer,
        (
            GoldSelector,
            GoldDensityWeigher,
            GoldNoveltyScorer,
            GoldLabelPredictor,
            GoldPredictionAnalyzer,
        ),
    ):
        assert doer.include_vectorized_in_table is False
    if isinstance(doer, GoldDoerWithTable):
        assert doer.collate_fn is collate_keeping_sequences_as_sequences
        assert doer.to_keep_schema is None
        assert doer.min_pxt_insert_size == 100
        assert doer.batch_size == 1
        assert doer.num_workers == 0
        assert doer.table_path == "unit_test.doer"
        assert doer.label_key is None
        assert doer._MINIMAL_SCHEMA["idx"] == pxt.Required[pxt.Int]


def test_custom_settings(make_doer):
    def collate_fn(batch):
        return batch

    schema = {"label": pxt.String}
    kwargs = {"allow_existing": False, "drop_table": True, "max_batches": 3}
    if make_doer is not GoldDoer:
        kwargs.update(
            collate_fn=collate_fn,
            to_keep_schema=schema,
            min_pxt_insert_size=10,
            batch_size=4,
            num_workers=2,
        )
        if make_doer.func is not GoldLabelPredictor:
            kwargs["label_key"] = "labels"

    doer = make_doer(**kwargs)

    assert doer.allow_existing is False
    assert doer.drop_table is True
    assert doer.max_batches == 3
    if make_doer is not GoldDoer:
        assert doer.collate_fn is collate_fn
        assert doer.to_keep_schema is schema
        assert doer.min_pxt_insert_size == 10
        assert doer.batch_size == 4
        assert doer.num_workers == 2
        assert doer.table_path == "unit_test.doer"
        assert doer.label_key == kwargs.get("label_key")


class _DoerWithKeys(GoldDoerWithTable):
    def __init__(
        self,
        data_key: str | None = "data",
        target_key: str | None = "target",
        output_key: str | None = "output",
        **kwargs,
    ) -> None:
        self.data_key = data_key
        self.target_key = target_key
        self.output_key = output_key
        super().__init__(table_path="unit_test.doer", **kwargs)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param(
            {"label_key": "idx"},
            r"label_key='idx' collides with the identity column 'idx'",
            id="key_is_identity",
        ),
        pytest.param(
            {"data_key": "a", "output_key": "a", "target_key": "b", "label_key": "b"},
            r"share the same column name: 'a' \(data_key, output_key\); "
            r"'b' \(target_key, label_key\)",
            id="all_duplicates_reported",
        ),
        pytest.param(
            {"to_keep_schema": {"idx": pxt.Int, "label": pxt.String}},
            r"cannot redefine the identity columns \['idx'\]",
            id="kept_identity",
        ),
        pytest.param(
            {"output_key": "idx_vector"},
            r"output_key='idx_vector' collides with the identity column "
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
        output_key=None,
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
    assert not hasattr(GoldDoer, "RESERVED_KEYS")
    assert not hasattr(GoldDoer, "_RESERVED_KEYS")
    assert not hasattr(GoldDoer, "_key_attributes")
    assert not hasattr(GoldDoer, "_identity_column_names")
    assert not hasattr(GoldDoer, "_validate_key_attributes")


def test_doer_id_is_unique_per_type_stable_and_read_only():
    first = GoldDoer()
    second = GoldDoer()
    other = GoldDoerWithTable(table_path="unit_test.doer")
    assert first.doer_id
    assert first.doer_id == second.doer_id
    assert first.doer_id != other.doer_id
    with pytest.raises(AttributeError):
        first.doer_id = "other"


@pytest.fixture
def result_table_path():
    pxt.create_dir("unit_test", if_exists="ignore")
    yield "unit_test.doer"
    pxt.drop_dir("unit_test", force=True)


def _run_result_doer(doer, source, as_dataset=False):
    if isinstance(doer, GoldDescriptor):
        method = doer.describe_in_dataset if as_dataset else doer.describe_in_table
    else:
        method = doer.vectorize_in_dataset if as_dataset else doer.vectorize_in_table
    return method(source)


@pytest.mark.parametrize(
    "doer_type", [GoldDescriptor, GoldVectorizer], ids=lambda cls: cls.__name__
)
@pytest.mark.parametrize("source_kind", ["dataset", "table"])
def test_result_table_validates_input_and_resumes(
    result_table_path, doer_type, source_kind
):
    rows = [
        {"idx": idx, "data": torch.full((2, 2, 2), float(idx + 1))} for idx in range(2)
    ]
    doer = _table_doer(doer_type)(data_key="data", max_batches=1)
    if source_kind == "dataset":
        dataset = Subset(rows, [0, 1])
        source = UniqueDataset(dataset, "dataset-a")
        different_source = UniqueDataset(dataset, "dataset-b")
        expected_id, expected_type = "dataset-a", "Subset"
    else:
        as_array = [{"idx": row["idx"], "data": row["data"].numpy()} for row in rows]
        source = pxt.create_table("unit_test.source", source=as_array[:1])
        different_source = pxt.create_table("unit_test.other_source", source=as_array)
        expected_id = f"{source._id}_{source.get_metadata()['version']}"
        expected_type = "pixeltable.Table"

    table = _run_result_doer(doer, source)
    batch_count = table.count()
    assert batch_count > 0
    entry = table.get_metadata()["custom_metadata"]["goldener"][doer.doer_id]
    assert entry["input_id"] == expected_id
    assert entry["input_type"] == expected_type

    if source_kind == "table":
        source.insert(as_array[1:])
    reopened_doer = _table_doer(doer_type)(data_key="data")
    assert _run_result_doer(reopened_doer, source).count() == 2 * batch_count
    with pytest.raises(ValueError, match="created from input"):
        _run_result_doer(reopened_doer, different_source)
    if source_kind == "table":
        with pytest.raises(ValueError, match="created from input"):
            _run_result_doer(
                reopened_doer, UniqueDataset(Subset(rows, [0, 1]), expected_id)
            )


@pytest.mark.parametrize(
    "first_type", [GoldDescriptor, GoldVectorizer], ids=lambda cls: cls.__name__
)
def test_result_table_refuses_a_second_doer_type(result_table_path, first_type):
    first_source, second_source = [
        pxt.create_table(
            f"unit_test.source_{value}",
            source=[{"idx": 0, "data": np.full((2, 2, 2), value, dtype=np.float32)}],
        )
        for value in (1, 2)
    ]
    first_doer = _shared_result_doer(first_type)
    second_type = GoldVectorizer if first_type is GoldDescriptor else GoldDescriptor
    second_doer = _shared_result_doer(second_type)

    table = _run_result_doer(first_doer, first_source)
    metadata = table.get_metadata()["custom_metadata"]["goldener"]
    assert set(metadata) == {first_doer.doer_id}

    with pytest.raises(ValueError, match="created without Goldener metadata"):
        _run_result_doer(second_doer, second_source)
    assert set(table.get_metadata()["custom_metadata"]["goldener"]) == {
        first_doer.doer_id
    }
    assert (
        _run_result_doer(_shared_result_doer(first_type), first_source)._id == table._id
    )


def _shared_result_doer(doer_type):
    if doer_type is GoldDescriptor:
        return _table_doer(GoldDescriptor)(vectorizer=GoldTensorVectorizationTool())
    return _table_doer(GoldVectorizer)(data_key="data")


def test_table_doer_merges_reserved_keys_with_schema():
    assert GoldDoerWithTable._RESERVED_KEYS == frozenset({"idx", "idx_vector"})
    doer = GoldDoerWithTable(table_path="unit_test.doer")
    assert doer._identity_column_names() == {"idx", "idx_vector"}
    descriptor = _table_doer(GoldDescriptor)()
    assert descriptor._identity_column_names() == {"idx", "idx_vector"}


_IDENTITY_IDX_VECTOR = (
    r"label_key='idx_vector' collides with the identity column 'idx_vector'\."
)


@pytest.mark.parametrize(
    "cls",
    [
        pytest.param(GoldDoerWithTable, id="GoldDoerWithTable"),
        pytest.param(GoldDescriptor, id="GoldDescriptor"),
        pytest.param(GoldSelector, id="GoldSelector"),
        pytest.param(GoldClusterizer, id="GoldClusterizer"),
        pytest.param(GoldVectorizer, id="GoldVectorizer"),
        pytest.param(GoldNoveltyScorer, id="GoldNoveltyScorer"),
        pytest.param(GoldDensityWeigher, id="GoldDensityWeigher"),
        pytest.param(GoldPredictionAnalyzer, id="GoldPredictionAnalyzer"),
    ],
)
def test_rejects_idx_vector_label_on_each_table_doer(cls):
    with pytest.raises(ValueError, match=_IDENTITY_IDX_VECTOR):
        _table_doer(cls)(label_key="idx_vector")


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "3"])
def test_max_batches_rejects_invalid_values(make_doer, value):
    with pytest.raises(ValueError, match="max_batches must be a positive integer"):
        make_doer(max_batches=value)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("min_pxt_insert_size", 0),
        ("min_pxt_insert_size", -1),
        ("min_pxt_insert_size", 1.5),
        ("min_pxt_insert_size", True),
        ("batch_size", 0),
        ("batch_size", -1),
        ("batch_size", True),
        ("num_workers", -1),
        ("num_workers", 1.5),
        ("num_workers", True),
    ],
)
def test_table_doer_rejects_invalid_numeric_arguments(name, value):
    with pytest.raises(ValueError, match=f"{name} must be"):
        GoldDoerWithTable("unit_test.doer", **{name: value})
