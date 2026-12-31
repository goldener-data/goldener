from unittest.mock import Mock

import numpy as np
import pixeltable as pxt
import pytest
import torch

from goldener import GoldKnnLabelPredictionTool, GoldLabelPredictor
from goldener.select import DistanceType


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
    "as_table,include",
    [(False, False), (True, False), (True, True)],
    ids=["dataset", "reference", "copy"],
)
def test_prediction_resume_ids_and_retrieval(pxt_unit_test_dir, as_table, include):
    vectors = torch.eye(2)
    features = vectors.numpy() if as_table else vectors
    rows = [
        {"idx": idx, "idx_vector": vid, "vectorized": features[label]}
        for idx, vid, label in [(10, 3, 0), (10, 8, 1), (20, 9, 1)]
    ]
    source = pxt.create_table("unit_test.source", source=rows) if as_table else rows
    tool = GoldKnnLabelPredictionTool(k=1)
    tool.fit(vectors, vectors)
    predictor = GoldLabelPredictor(
        "unit_test.prediction",
        tool,
        include_tensors_in_table=include,
        max_batches=1,
        batch_size=2,
    )
    partial = predictor.predict_in_table(source)
    assert set(predictor.get_label_predictions(partial)) == {3, 8}
    predictor.max_batches = None
    tool.predict = Mock(wraps=tool.predict)
    completed = predictor.predict_in_table(source)
    assert ("vectorized" in completed.columns()) == (not as_table or include)
    tool.predict.assert_called_once()
    torch.testing.assert_close(tool.predict.call_args.args[0], vectors[1:])
    predictions = predictor.get_label_predictions(completed)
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
