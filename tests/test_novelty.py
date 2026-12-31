from statistics import mean
from unittest.mock import Mock

import pytest
import torch
import numpy as np
import pixeltable as pxt
from torch.utils.data import Dataset

from goldener.distance import DistanceType
from goldener.novelty import (
    GoldNearestNeighborNoveltyScoringTool,
    GoldNoveltyScorer,
)
from goldener.reduce import GoldReductionTool, GoldReductionToolWithFit


class VectorDataset(Dataset):
    def __init__(self, samples):
        self.samples = [
            {"idx": i, "idx_vector": i, **row} if isinstance(row, dict) else row
            for i, row in enumerate(samples)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class CountingNearestScorer(GoldNearestNeighborNoveltyScoringTool):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def score(self, x):
        self.calls += 1
        return super().score(x)


class OffsetReducer(GoldReductionToolWithFit):
    def __init__(self):
        self.fit_calls = 0
        self.offset = None

    @property
    def supports_transform(self) -> bool:
        return True

    def fit(self, x):
        self.fit_calls += 1
        self.offset = x.mean(dim=0)

    def transform(self, x):
        return x - self.offset

    def fit_transform(self, x):
        self.fit(x)
        return self.transform(x)


@pytest.fixture
def pxt_unit_test_dir():
    pxt.drop_dir("unit_test", force=True)
    pxt.create_dir("unit_test", if_exists="ignore")
    yield
    pxt.drop_dir("unit_test", force=True)


class TestGoldNearestNeighborNoveltyScoringTool:
    @pytest.mark.parametrize(
        "dtype",
        [torch.float16, torch.bfloat16, torch.float32, torch.float64],
        ids=["float16", "bfloat16", "float32", "float64"],
    )
    @pytest.mark.parametrize(
        ("distance", "expected"),
        [
            (DistanceType.COSINE, [0.0, 1.0, 1.0]),
            (DistanceType.EUCLIDEAN, [3.0, 1.0, 0.0]),
        ],
    )
    def test_nearest_reference_scores_and_blocks(self, distance, expected, dtype):
        reference = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        queries = torch.tensor([[4.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=dtype)
        tool = GoldNearestNeighborNoveltyScoringTool(distance, distance_batch_size=1)
        tool.fit(reference)

        scores = tool.score(queries)

        assert scores.dtype == torch.float32
        assert scores.device == queries.device
        assert scores.tolist() == pytest.approx(expected)
        unblocked = GoldNearestNeighborNoveltyScoringTool(
            distance, distance_batch_size=8
        )
        unblocked.fit(reference)
        assert torch.equal(unblocked.score(queries), scores)

    def test_fit_keeps_an_independent_reference(self):
        reference = torch.tensor([[1.0, 2.0]])
        reference.requires_grad_()
        tool = GoldNearestNeighborNoveltyScoringTool()
        tool.fit(reference)
        with torch.no_grad():
            reference.zero_()

        scores = tool.score(torch.tensor([[1.0, 2.0]]))
        assert scores.tolist() == pytest.approx([0.0], abs=1e-6)

    def test_tool_validates_fit_and_query_contract(self):
        tool = GoldNearestNeighborNoveltyScoringTool()
        with pytest.raises(ValueError, match="Fit the novelty scorer"):
            tool.score(torch.ones((1, 2)))
        with pytest.raises(ValueError, match="positive length"):
            tool.fit(torch.empty((0, 2)))
        with pytest.raises(ValueError, match="2D floating tensor"):
            tool.fit(torch.ones(2))
        with pytest.raises(ValueError, match="finite"):
            tool.fit(torch.tensor([[float("nan")]]))
        tool.fit(torch.ones((1, 2)))
        with pytest.raises(ValueError, match="positive length"):
            tool.score(torch.empty((0, 2)))
        with pytest.raises(ValueError, match="feature_dim"):
            tool.score(torch.ones((1, 3)))


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestGoldNoveltyScorer:
    def test_interrupted_scoring_reuses_completed_chunks(self, monkeypatch):
        source = pxt.create_table(
            "unit_test.source",
            source=[
                {
                    "idx": i // 2,
                    "idx_vector": vid,
                    "features": np.array(features, dtype=np.float32),
                }
                for i, (vid, features) in enumerate(
                    [(100, [1, 0]), (105, [0, 1]), (111, [-1, 0])]
                )
            ],
        )

        def make_scorer():
            tool = CountingNearestScorer()
            tool.fit(torch.tensor([[1.0, 0.0]]))
            return tool, GoldNoveltyScorer(
                "unit_test.scores",
                tool,
                vectorized_key="features",
                result_key="distance",
                include_tensors_in_table=True,
                chunk=1,
            )

        tool, scorer = make_scorer()
        score = tool.score

        def interrupt(vectors):
            if tool.calls == 1:
                raise RuntimeError("interrupted")
            return score(vectors)

        with monkeypatch.context() as patch:
            patch.setattr(tool, "score", interrupt)
            with pytest.raises(RuntimeError, match="interrupted"):
                scorer.score_in_table(source)
        partial = pxt.get_table(scorer.table_path)
        assert len(scorer.get_novelty_scores_per_idx(partial, "distance")) == 1
        resumed_tool, resumed = make_scorer()
        table = resumed.score_in_table(source)
        assert resumed.get_novelty_scores_per_idx(table, "distance") == pytest.approx(
            {100: 0.0, 105: 1.0, 111: 2.0}
        )
        assert resumed_tool.calls == 2
        resumed.score_in_table(source)
        assert resumed_tool.calls == 2

    def test_external_tool_state_is_preserved_when_scoring_query_chunks(self):
        reducer = OffsetReducer()
        vectors = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
        reducer.fit(vectors)
        tool = GoldNearestNeighborNoveltyScoringTool()
        tool.fit(reducer.transform(vectors))
        queries = VectorDataset(
            [
                {"vectorized": torch.tensor([1.0, 0.0]), "idx": 2},
                {"vectorized": torch.tensor([3.0, 0.0]), "idx": 3},
            ]
        )
        scorer = GoldNoveltyScorer(
            table_path="unit_test.novelty_reduced",
            scorer=tool,
            reducer=reducer,
            chunk=1,
        )

        result = scorer.score_in_table(queries)

        assert reducer.fit_calls == 1
        assert reducer.offset.tolist() == [1.0, 0.0]
        assert GoldNoveltyScorer.get_novelty_scores_per_idx(result) == pytest.approx(
            {0: 1.0, 1: 0.0}
        )
        scorer.score_in_table(queries)
        assert reducer.fit_calls == 1

    def test_scored_dataset_survives_table_cleanup(self):
        tool = GoldNearestNeighborNoveltyScoringTool()
        tool.fit(torch.tensor([[1.0, 0.0]]))
        scorer = GoldNoveltyScorer("unit_test.novelty_dataset", tool, drop_table=True)
        queries = VectorDataset([{"vectorized": x} for x in torch.eye(2)])
        result = scorer.score_in_dataset(queries)
        assert pxt.get_table(scorer.table_path, if_not_exists="ignore") is None
        assert {row["idx_vector"]: row["novelty"] for row in result} == pytest.approx(
            {0: 0.0, 1: 1.0}
        )

    @pytest.mark.parametrize("copy", [False, True], ids=["source-only", "retained"])
    def test_pending_score_after_source_row_disappears(self, copy):
        source = pxt.create_table(
            "unit_test.source",
            source=[
                {"idx": 4, "idx_vector": vid, "vectorized": vec.numpy()}
                for vid, vec in zip([90, 95], torch.eye(2), strict=True)
            ],
        )
        tool = GoldNearestNeighborNoveltyScoringTool()
        tool.fit(torch.tensor([[1.0, 0.0]]))
        scorer = GoldNoveltyScorer(
            "unit_test.scores", tool, include_tensors_in_table=copy
        )
        scorer.stage_source(source)
        source.delete(source.idx_vector == 95)
        if copy:
            table = scorer.score_in_table(source)
            assert scorer.get_novelty_scores_per_idx(table) == pytest.approx(
                {90: 0.0, 95: 1.0}
            )
        else:
            with pytest.raises(ValueError, match="missing from the supplied source"):
                scorer.score_in_table(source)

    @pytest.mark.parametrize(
        "supports_transform, output, match",
        [
            pytest.param(False, None, "supports transform", id="unsupported-transform"),
            pytest.param(
                True, torch.ones((2, 2)), "preserve", id="changed-vector-count"
            ),
            pytest.param(True, torch.ones((1, 1, 2)), None, id="non-2d-output"),
        ],
    )
    def test_reducer_preserves_query_rows_and_passes_output_to_scorer(
        self, supports_transform, output, match
    ):
        reducer = Mock(spec=GoldReductionTool, supports_transform=supports_transform)
        reducer.transform.return_value = output
        tool = Mock(spec=GoldNearestNeighborNoveltyScoringTool, fitted=True)
        tool.score.side_effect = lambda vectors: torch.zeros(len(vectors))
        scorer = GoldNoveltyScorer(
            "unit_test.invalid_reducer",
            scorer=tool,
            reducer=reducer,
        )
        source = VectorDataset([{"vectorized": torch.ones(2)}])

        if match is not None:
            with pytest.raises(ValueError, match=match):
                scorer.score_in_table(source)
            tool.score.assert_not_called()
        else:
            result = scorer.score_in_table(source)
            assert scorer.get_novelty_scores_per_idx(result) == {0: 0.0}
            tool.score.assert_called_once()
            assert torch.equal(tool.score.call_args.args[0], output)

    @pytest.mark.parametrize(
        "output, match",
        [
            pytest.param(torch.zeros(2), "one entry per row", id="wrong-score-count"),
            pytest.param(torch.tensor([float("nan")]), "finite", id="nonfinite-score"),
        ],
    )
    def test_invalid_scorer_output_leaves_row_pending(self, output, match):
        tool = GoldNearestNeighborNoveltyScoringTool()
        tool.fit(torch.ones((1, 2)))
        tool.score = Mock(return_value=output)
        scorer = GoldNoveltyScorer(
            "unit_test.invalid_score_output",
            scorer=tool,
        )
        source = VectorDataset([{"vectorized": torch.ones(2)}])

        with pytest.raises(ValueError, match=match):
            scorer.score_in_table(source)

        table = pxt.get_table(scorer.table_path)
        assert table.count() == 1
        assert table.collect()[0]["novelty"] is None

    @pytest.mark.parametrize(
        "source_kind, per_label",
        [
            pytest.param("dataset", False, id="dataset-shared-tool"),
            pytest.param("table", True, id="table-per-label-tools"),
        ],
    )
    def test_scores_labels_with_shared_or_separate_tools(self, source_kind, per_label):
        samples = [
            {
                "idx": 9,
                "idx_vector": 20,
                "vectorized": np.array([1.0, 0.0], dtype=np.float32),
                "label": "a",
            },
            {
                "idx": 9,
                "idx_vector": 30,
                "vectorized": np.array([1.0, 0.0], dtype=np.float32),
                "label": "all_labels",
            },
        ]
        source = (
            pxt.create_table("unit_test.label_source", source=samples)
            if source_kind == "table"
            else VectorDataset(
                [
                    {**sample, "vectorized": torch.from_numpy(sample["vectorized"])}
                    for sample in samples
                ]
            )
        )
        first = CountingNearestScorer()
        first.fit(torch.tensor([[1.0, 0.0]]))
        second = CountingNearestScorer()
        second.fit(torch.tensor([[0.0, 1.0]]))
        scorer = GoldNoveltyScorer(
            table_path="unit_test.label_scores",
            scorer={"a": first, "all_labels": second} if per_label else first,
            label_key="label",
            chunk=1,
            batch_size=2,
            max_batches=1 if per_label else None,
        )
        if per_label:
            del scorer.scorer["all_labels"]
            with pytest.raises(ValueError, match="No scorer for labels.*all_labels"):
                scorer.score_in_table(source)
            assert first.calls == 0
            scorer.scorer["all_labels"] = second

        result = scorer.score_in_table(source)

        assert scorer.get_novelty_scores_per_idx(result) == pytest.approx(
            {20: 0.0, 30: 1.0 if per_label else 0.0}
        )
        assert first.calls == (1 if per_label else 2)
        assert second.calls == (1 if per_label else 0)
        assert {row["label"] for row in result.select(result.label).collect()} == {
            "a",
            "all_labels",
        }

    @pytest.mark.parametrize(
        "options, expected",
        [
            pytest.param(
                {"threshold": 0.0, "k": 3},
                [(111, 2.0), (105, 1.0)],
                id="highest-vectors-above-threshold",
            ),
            pytest.param(
                {"threshold": 2.0, "k": 3, "best": False},
                [(100, 0.0), (105, 1.0)],
                id="lowest-vectors-below-threshold",
            ),
            pytest.param(
                {"k": 1},
                [(111, 2.0)],
                id="limit-results",
            ),
            pytest.param(
                {"idx_key": "idx", "k": 2},
                [(2, 2.0), (1, 1.0)],
                id="highest-samples-use-max",
            ),
            pytest.param(
                {
                    "idx_key": "idx",
                    "aggregation": mean,
                    "threshold": 1.0,
                    "best": False,
                },
                [(1, 0.5)],
                id="aggregate-before-filtering",
            ),
            pytest.param(
                {"idx_key": "idx", "label_key": "label", "label_value": "a", "k": 2},
                [(2, 2.0), (1, 0.0)],
                id="filter-label-before-aggregating",
            ),
            pytest.param({"k": 0}, [], id="zero-limit"),
            pytest.param(
                {"label_key": "label", "label_value": "absent"}, [], id="missing-label"
            ),
        ],
    )
    def test_retrieve_novelty_scores(self, options, expected):
        table = pxt.create_table(
            "unit_test.retrieval_scores",
            schema={
                "idx": pxt.Int,
                "idx_vector": pxt.Int,
                "novelty_score": pxt.Float,
                "label": pxt.String,
            },
        )
        table.insert(
            [
                {"idx": 1, "idx_vector": 100, "novelty_score": 0.0, "label": "a"},
                {"idx": 1, "idx_vector": 105, "novelty_score": 1.0, "label": "b"},
                {"idx": 2, "idx_vector": 111, "novelty_score": 2.0, "label": "a"},
                {"idx": 3, "idx_vector": 120, "novelty_score": None, "label": "a"},
            ]
        )
        scores = GoldNoveltyScorer.get_novelty_scores_per_idx(
            table, "novelty_score", **options
        )

        assert list(scores.items()) == expected


def test_retrieval_rejects_negative_limit():
    with pytest.raises(ValueError, match="k must be a nonnegative integer"):
        GoldNoveltyScorer.get_novelty_scores_per_idx(Mock(spec=pxt.Table), k=-1)
