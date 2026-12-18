from unittest.mock import Mock

import pixeltable as pxt
import pytest
import torch
from torch.utils.data import Subset

from goldener import (
    GoldDatasetMatcher,
    GoldDatasetMatchingTool,
    GoldMMDMatchingTool,
    GoldReductionToolWithFit,
)
from goldener.distance import DistanceType
from goldener.pxt_utils import get_pxt_table_primary_keys


@pytest.mark.parametrize(
    "distance,exponent", [(DistanceType.COSINE, 1.0), (DistanceType.EUCLIDEAN, 2.5)]
)
def test_mmd_permutation_test(distance, exponent):
    reference = torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(12, 1)
    query = torch.tensor([[0.0, 2.0]]).repeat(10, 1)
    generator = torch.Generator().manual_seed(10)
    tool = GoldMMDMatchingTool(distance, generator=generator)
    with pytest.raises(ValueError, match="fit"):
        tool.detect(query)
    tool.fit(reference)
    with pytest.raises(ValueError, match="feature width"):
        tool.detect(torch.ones(2, 3))
    reference.zero_()
    state = tool.random_state
    assert torch.equal(state, generator.get_state())
    result = tool.detect(query)
    assert result["mmd2"] == pytest.approx(
        2 * (1 - torch.exp(torch.tensor(-exponent)).item())
    )
    assert result["p_value"] == 0.01
    assert not torch.equal(state, generator.get_state())
    tool.update_random_state(state)
    assert torch.equal(state, generator.get_state())
    assert tool.detect(query) == result
    tool.fit(query[:1])
    assert tool.detect(query) == pytest.approx({"mmd2": 0.0, "p_value": 1.0})


@pytest.mark.parametrize(
    "x",
    [
        torch.ones(2),
        torch.empty(0, 2),
        torch.ones(1, 2, dtype=torch.long),
        torch.tensor([[float("nan"), 0.0]]),
    ],
)
def test_invalid_vectors(x):
    tool = GoldMMDMatchingTool()
    with pytest.raises(ValueError, match="x"):
        tool.fit(x)
    assert not tool.fitted


@pytest.fixture
def vectors():
    pxt.drop_dir("unit_test", force=True)
    pxt.create_dir("unit_test")
    rows = [
        {"idx": i // 2, "idx_vector": 10 * i + 3, "vec": x}
        for i, x in enumerate(torch.eye(6))
    ]
    yield Subset(rows, range(len(rows)))
    pxt.drop_dir("unit_test", force=True)


def test_history_and_table_state(vectors):
    path = "unit_test.reports"
    matcher = GoldDatasetMatcher(
        path, match_key="stats", vectorized_key="vec", drop_table=True, random_state=42
    )
    assert torch.equal(
        matcher.matcher.random_state, torch.Generator().manual_seed(42).get_state()
    )
    with pytest.raises(ValueError, match="name"):
        matcher.match_in_table(vectors)
    with pytest.raises(ValueError, match="reference"):
        matcher.match_in_table(vectors, "first")
    table = matcher.fit_detector(vectors)
    assert {(r["idx"], r["idx_vector"]) for r in table.collect()} == {
        (i // 2, 10 * i + 3) for i in range(6)
    }
    history = matcher.match_in_table(table)
    assert get_pxt_table_primary_keys(history) == {"name"}
    first = next(iter(history.collect()))
    assert first["stats"] == pytest.approx({"mmd2": 0.0, "p_value": 1.0})
    with pytest.raises(ValueError, match="already exists"):
        matcher.match_in_table(table)
    table.insert([{"idx": 10, "idx_vector": 555, "vec": torch.ones(6).numpy()}])
    reports = list(matcher.match_in_dataset(table))
    assert {r["size"] for r in reports} == {6, 7}
    assert matcher.get_match(first["name"]) == first["stats"]
    with pytest.raises(ValueError, match="allow_existing"):
        GoldDatasetMatcher(path, allow_existing=False).match_in_table(table)
    with pytest.raises(ValueError, match="schema"):
        GoldDatasetMatcher(path).match_in_table(table)


def test_resume_sampling_and_reduction(vectors):
    tool = Mock(spec=GoldDatasetMatchingTool)
    tool.match.return_value = {"score": 1.0}
    reducer = Mock(spec=GoldReductionToolWithFit)
    reducer.transform.side_effect = lambda x: x[:, :4]
    matcher = GoldDatasetMatcher(
        "unit_test.history",
        tool,
        reducer,
        vectorized_key="vec",
        chunk=3,
        batch_size=2,
        max_batches=1,
        random_state=7,
        drop_table=True,
    )
    reads = []

    class RecordingRows(list):
        def __getitem__(self, index):
            reads.append(index)
            return super().__getitem__(index)

    vectors.dataset = RecordingRows(vectors.dataset)
    with pytest.raises(RuntimeError, match="max_batches"):
        matcher.match_in_table(vectors, "test", vectors)
    assert reads == [0, 1]
    assert pxt.get_table("unit_test.history", if_not_exists="ignore") is None
    tool.match.assert_not_called()
    matcher.max_batches = None
    history = matcher.match_in_table(vectors, "test", vectors)
    assert reads == list(range(len(vectors))) * 2
    assert list(history.collect()) == [
        {"name": "test", "size": 6, "match": {"score": 1.0}}
    ]
    assert len(pxt.list_tables("unit_test")) == 1
    reducer.fit.assert_called_once()
    ref, query = [call.args[0] for call in reducer.transform.call_args_list]
    assert torch.equal(reducer.fit.call_args.args[0], ref)
    assert ref.shape == query.shape == (3, 6)
    assert not torch.equal(ref, query)
    assert torch.equal(tool.fit.call_args.args[0], ref[:, :4])
    assert torch.equal(tool.match.call_args.args[0], query[:, :4])
    matcher.match_in_table(vectors, "next", vectors)
    assert tool.fit.call_count == 2


def test_failed_fit_does_not_reuse_reference(vectors):
    tool = Mock(spec=GoldDatasetMatchingTool)
    tool.fit.side_effect = [ValueError("fit failed"), None]
    matcher = GoldDatasetMatcher("unit_test.history", tool, vectorized_key="vec")
    with pytest.raises(ValueError, match="fit failed"):
        matcher.fit_detector(vectors)
    vectors.dataset[0]["vec"] = torch.full((6,), 7.0)
    table = matcher.fit_detector(vectors)
    assert table.count() == 6
    assert (tool.fit.call_args.args[0] == 7.0).all(dim=1).any()


def test_unsupported_capabilities():
    path = "unit_test.history"
    with pytest.raises(NotImplementedError, match="Distributed"):
        GoldDatasetMatcher(path, distribute=True)
    matcher = GoldDatasetMatcher(path)
    with pytest.raises(NotImplementedError, match="Distributed"):
        matcher.distribute = True
    reducer = Mock(spec=GoldReductionToolWithFit, supports_transform=False)
    with pytest.raises(ValueError, match="transform"):
        GoldDatasetMatcher(path, reducer=reducer)
