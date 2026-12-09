from unittest.mock import Mock

import numpy as np
import pixeltable as pxt
import pytest
import torch

from goldener import GoldKnnLabelPredictionTool, GoldLabelPredictor
from goldener.select import DistanceType


@pytest.fixture
def pxt_unit_test_dir():
    pxt.drop_dir("unit_test", force=True)
    pxt.create_dir("unit_test", if_exists="ignore")
    yield
    pxt.drop_dir("unit_test", force=True)


@pytest.mark.parametrize(
    "distance, block_size",
    [
        pytest.param(DistanceType.COSINE, 1, id="cosine-blocked"),
        pytest.param(DistanceType.EUCLIDEAN, 8, id="euclidean-single-block"),
    ],
)
def test_neighbor_vote_fractions_and_reference_snapshot(distance, block_size):
    reference = torch.tensor([[1.0, 0.0], [1.0, 0.1], [1.0, 0.2], [0.0, 1.0]])
    targets = torch.tensor([[1, 0, 1], [0, 1, 0], [0, 1, 0], [1, 0, 0]])
    tool = GoldKnnLabelPredictionTool(
        k=3, distance=distance, distance_batch_size=block_size
    )
    tool.fit(reference, targets)
    reference.zero_()
    targets.zero_()

    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    expected = torch.tensor([[1 / 3, 2 / 3, 1 / 3], [1 / 3, 2 / 3, 0.0]])
    torch.testing.assert_close(tool.predict(queries), expected)


@pytest.mark.parametrize(
    "targets, k, match",
    [
        pytest.param(
            torch.tensor([[1, 0], [0, 0]]), 1, "at least 1 class", id="empty-target"
        ),
        pytest.param(torch.tensor([[1, 0]]), 1, "one entry per row", id="row-mismatch"),
        pytest.param(torch.eye(2), 3, "exceeds the number", id="too-many-neighbors"),
    ],
)
def test_invalid_reference(targets, k, match):
    with pytest.raises(ValueError, match=match):
        GoldKnnLabelPredictionTool(k=k).fit(torch.eye(2), targets)


def test_prediction_requires_fit_and_matching_features():
    tool = GoldKnnLabelPredictionTool(k=1)
    doer = GoldLabelPredictor("unit_test.prediction", predictor=tool)
    with pytest.raises(ValueError, match="Fit"):
        doer.predict_in_table([])
    tool.fit(torch.eye(2), torch.eye(2))
    with pytest.raises(ValueError, match="feature_dim"):
        tool.predict(torch.ones(1, 3))


@pytest.mark.parametrize(
    "source_type, retain_vectors",
    [
        pytest.param("dataset", False, id="dataset-keeps-vectors"),
        pytest.param("table", False, id="table-reads-source-vectors"),
        pytest.param("table", True, id="table-keeps-vectors"),
    ],
)
def test_prediction_resume_ids_and_retrieval(
    pxt_unit_test_dir, source_type, retain_vectors
):
    vectors = torch.eye(2)
    source = [
        {"idx": 10, "idx_vector": 3, "v": vectors[0], "note": "a"},
        {"idx": 10, "idx_vector": 8, "v": vectors[1], "note": "b"},
        {"idx": 20, "idx_vector": 9, "v": vectors[1], "note": "c"},
    ]
    if source_type == "table":
        table = pxt.create_table(
            "unit_test.source",
            {
                "idx": pxt.Int,
                "idx_vector": pxt.Required[pxt.Int],
                "v": pxt.Array[(2,), np.float32],
                "note": pxt.String,
            },
            primary_key="idx_vector",
        )
        table.insert([{**row, "v": row["v"].numpy()} for row in source])
        source = table

    settings = dict(
        table_path="unit_test.prediction",
        vectorized_key="v",
        prediction_key="scores",
        include_vectorized_in_table=retain_vectors,
        to_keep_schema={"note": pxt.String},
        batch_size=2,
    )
    tool = GoldKnnLabelPredictionTool(k=1)
    tool.fit(vectors, vectors)
    first = GoldLabelPredictor(predictor=tool, max_batches=1, **settings)
    partial = first.predict_in_table(source)
    assert len(first.get_label_predictions(partial, "scores")) == 2

    restored_tool = GoldKnnLabelPredictionTool(k=1)
    restored_tool.fit(vectors, vectors)
    restored = GoldLabelPredictor(predictor=restored_tool, **settings)
    restored_tool.predict = Mock(wraps=restored_tool.predict)
    completed = restored.predict_in_table(source)
    assert restored_tool.predict.call_count == 1
    assert len(restored_tool.predict.call_args.args[0]) == 1
    assert completed.count() == 3
    assert ("v" in completed.columns()) == (source_type == "dataset" or retain_vectors)
    assert {
        row["idx_vector"]: (row["idx"], row["note"])
        for row in completed.select(
            completed.idx_vector, completed.idx, completed.note
        ).collect()
    } == {3: (10, "a"), 8: (10, "b"), 9: (20, "c")}
    predictions = restored.get_label_predictions(completed, "scores")
    assert {idx: values.tolist() for idx, values in predictions.items()} == {
        3: [1.0, 0.0],
        8: [0.0, 1.0],
        9: [0.0, 1.0],
    }


def test_retrieve_array_predictions(pxt_unit_test_dir):
    table = pxt.create_table(
        "unit_test.array_predictions",
        {"idx": pxt.Int, "idx_vector": pxt.Int, "scores": pxt.Array},
    )
    table.insert(
        [
            {"idx": 10, "idx_vector": 3, "scores": np.array([0.75, 0.25])},
            {"idx": 10, "idx_vector": 8, "scores": np.array([0.25, 0.75])},
            {"idx": 20, "idx_vector": 9, "scores": np.array([0.0, 1.0])},
            {"idx": 30, "idx_vector": 11, "scores": None},
        ]
    )
    retrieve = GoldLabelPredictor.get_label_predictions
    vectors = retrieve(table, "scores")
    assert set(vectors) == {3, 8, 9}
    torch.testing.assert_close(
        vectors[8], torch.tensor([0.25, 0.75], dtype=vectors[8].dtype)
    )
    samples = retrieve(table, "scores", idx_key="idx")
    assert samples[10].tolist() == [0.75, 0.75]
    assert list(retrieve(table, "scores", idx_key="idx", threshold=0.75, k=1)) == [20]
    assert list(retrieve(table, "scores", idx_key="idx", best=False, k=1)) == [20]
    selected = retrieve(
        table,
        "scores",
        idx_key="idx",
        target_position=1,
        threshold=0.75,
        best=False,
        k=1,
        aggregation=torch.mean,
    )
    assert list(selected) == [10]
    assert selected[10].ndim == 0
    assert selected[10].item() == 0.5
    with pytest.raises(ValueError, match="target_position"):
        retrieve(table, "scores", target_position=2)
