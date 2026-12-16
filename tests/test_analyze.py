import numpy as np
import pixeltable as pxt
import pytest
import torch

from goldener.analyze import (
    GoldHardPredictionAnalysisTool,
    GoldPredictionAnalyzer,
    PredictionAnalysis,
)


class TestGoldHardPredictionAnalysisTool:
    @pytest.mark.parametrize(
        ("include_non_target", "expected"),
        [(True, [0.75, 0.8, 0.9]), (False, [0.8, 0.8, 0.0])],
        ids=["with-non-targets", "targets-only"],
    )
    def test_probability_severity_includes_optional_non_targets(
        self, include_non_target: bool, expected: list[float]
    ) -> None:
        tool = GoldHardPredictionAnalysisTool("probability", include_non_target)
        preds = torch.tensor([[0.9, 0.2, 0.4, 0.7]]).repeat(3, 1)
        target = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0]])
        chunks = [
            tool.analyse(torch.ones(len(x), 2), x, y)
            for x, y in zip(preds.split(2), target.split(2), strict=True)
        ]
        result = PredictionAnalysis.from_analyses(chunks)
        assert result.mode == "probability"
        assert result.n_vectors == 3
        torch.testing.assert_close(result.vector_scores, torch.tensor(expected))
        assert result.score == pytest.approx(np.mean(expected))
        assert result.variance == pytest.approx(np.var(expected))
        assert result.min_score == pytest.approx(min(expected))
        assert result.max_score == pytest.approx(max(expected))
        torch.testing.assert_close(
            result.min_target_probability,
            torch.tensor([0.2, 0.2, float("nan")]),
            equal_nan=True,
        )
        torch.testing.assert_close(
            result.max_non_target_probability,
            torch.tensor([0.7, float("nan"), 0.9]),
            equal_nan=True,
        )

    @pytest.mark.parametrize(
        "include_non_target", [True, False], ids=["include", "exclude"]
    )
    @pytest.mark.parametrize(
        "mode,preds,expected",
        [
            pytest.param("loss", [0.2, 0.8], [0.2, 0.8], id="loss"),
            pytest.param(
                "probability", [[0.9, 0.2], [0.1, 0.6]], [0.1, 0.4], id="uncertainty"
            ),
        ],
    )
    def test_scores_without_targets(self, mode, preds, expected, include_non_target):
        tool = GoldHardPredictionAnalysisTool(mode, include_non_target)
        result = tool.analyse(torch.ones(2, 1), torch.tensor(preds))
        torch.testing.assert_close(result.vector_scores, torch.tensor(expected))
        assert result.min_target_probability is None
        assert result.max_non_target_probability is None

    @pytest.mark.parametrize(
        "options,message",
        [
            pytest.param(
                {"include_non_target": 1},
                "include_non_target must be a boolean",
                id="non-boolean",
            ),
            pytest.param({"mode": "unknown"}, "mode must be", id="unsupported-mode"),
        ],
    )
    def test_invalid_analysis_options(self, options, message):
        with pytest.raises(ValueError, match=message):
            GoldHardPredictionAnalysisTool(**options)

    @pytest.mark.parametrize(
        "chunks,message",
        [
            pytest.param([], "empty|at least one", id="empty"),
            pytest.param(
                [{"mode": "loss"}, {"mode": "probability"}],
                "same mode",
                id="mixed-modes",
            ),
            pytest.param(
                [{}, {"min_target_probability": torch.tensor([0.3])}],
                "min_target_probability",
                id="partial-min",
            ),
            pytest.param(
                [{"max_non_target_probability": torch.tensor([0.7])}, {}],
                "max_non_target_probability",
                id="partial-max",
            ),
        ],
    )
    def test_incompatible_analysis_chunks(self, chunks, message):
        analyses = [
            PredictionAnalysis.from_scores(torch.tensor([0.7]), **kwargs)
            for kwargs in chunks
        ]
        with pytest.raises(ValueError, match=message):
            PredictionAnalysis.from_analyses(analyses)


@pytest.mark.usefixtures("pxt_unit_test_dir")
class TestGoldPredictionAnalyzer:
    @pytest.mark.parametrize(
        "as_table,prediction,with_target,expected",
        [
            pytest.param(True, [0.2, 0.7], False, 0.3, id="table"),
            pytest.param(True, [0.2, 0.7], True, 0.75, id="table-target"),
            pytest.param(False, [0.2, 0.7], True, 0.75, id="dataset-target"),
            pytest.param(False, 0.6, False, 0.4, id="scalar-dataset"),
        ],
    )
    def test_retains_prediction_inputs(
        self, as_table, prediction, with_target, expected
    ):
        row = dict(
            idx=1,
            idx_vector=5,
            features=np.ones(3, dtype=np.float32),
            pred=np.array(prediction, dtype=np.float32),
        )
        if with_target:
            row["truth"] = np.array([1, 0], dtype=np.int64)
        source = (
            pxt.create_table("unit_test.source", source=[row]) if as_table else [row]
        )
        analyzer = GoldPredictionAnalyzer(
            "unit_test.inferred",
            GoldHardPredictionAnalysisTool("probability"),
            vectorized_key="features",
            prediction_key="pred",
            target_key="truth" if with_target else None,
            cluster_key=None,
            analysis_key="severity",
            include_vectorized_in_table=as_table,
        )
        table = analyzer.analyze_in_table(source)
        (stored,) = table.select().collect()
        for key, value in row.items():
            np.testing.assert_array_equal(stored[key], value)
        (group,) = analyzer.get_prediction_analyses(table, analysis_key="severity")
        assert group["analysis"].score == pytest.approx(expected)

    def test_dataset_keeps_losses_and_generated_indices_after_drop(self):
        analyzer = GoldPredictionAnalyzer(
            "unit_test.losses",
            GoldHardPredictionAnalysisTool(),
            cluster_key=None,
            drop_table=True,
            batch_size=2,
        )
        source = [
            {"vectorized": torch.ones(3), "performance": torch.tensor(loss)}
            for loss in (0.3, 0.7)
        ]
        dataset = analyzer.analyze_in_dataset(source)
        assert pxt.get_table(analyzer.table_path, if_not_exists="ignore") is None
        samples = list(dataset)
        assert [(s["idx"], s["idx_vector"]) for s in samples] == [(0, 0), (1, 1)]
        assert [s["performance"] for s in samples] == pytest.approx([0.3, 0.7])
        assert all(
            s["analysis"]["analysis"]["score"] == pytest.approx(0.5) for s in samples
        )

    @pytest.mark.parametrize(
        "as_table,label_key,cluster_key,expected",
        [
            pytest.param(False, None, None, [[0, 1, 2, 3]], id="global"),
            pytest.param(False, "category", None, [[0, 2, 3], [1]], id="label"),
            pytest.param(False, None, "cluster", [[0, 1, 2], [3]], id="cluster"),
            pytest.param(
                True, "category", "cluster", [[0, 2], [1], [3]], id="label-cluster"
            ),
            pytest.param(True, None, None, [[0, 1, 2, 3]], id="table-partial-group"),
        ],
    )
    def test_analysis_resumes_by_group(
        self, as_table, label_key, cluster_key, expected, monkeypatch
    ):
        vector_ids = [42, 7, 23, 11]
        scores = [0.6, 0.3, 0.8, 0.1]
        rows = [
            dict(
                idx=i,
                idx_vector=vector_ids[i],
                vectorized=np.array([1.0], dtype=np.float32),
                performance=np.array([1 - scores[i]], dtype=np.float32),
                cluster=cluster,
                category=label,
            )
            for i, (label, cluster) in enumerate(
                [("a", 0), ("b", 0), ("a", 0), ("a", 1)]
            )
        ]
        source = (
            pxt.create_table("unit_test.analysis_source", source=rows)
            if as_table
            else rows
        )
        tool = GoldHardPredictionAnalysisTool("probability")
        analyzer = GoldPredictionAnalyzer(
            "unit_test.analysis_resume",
            tool,
            label_key=label_key,
            cluster_key=cluster_key,
            batch_size=2,
            chunk=2,
            max_batches=1,
        )
        result = analyzer.analyze_in_table(source)
        assert result.count() == 2
        assert ("vectorized" in result.columns()) == (not as_table)
        partial = analyzer.get_prediction_analyses(result)
        assert sorted(
            i for group in partial for i in group["vector_indices"].tolist()
        ) == sorted(
            row["idx_vector"] for row in result.select(result.idx_vector).collect()
        )
        analyzer.max_batches = None
        completed = analyzer.analyze_in_table(source)
        assert completed.count() == 4
        groups = analyzer.get_prediction_analyses(completed)
        for group, samples in zip(groups, expected, strict=True):
            indices = group["sample_indices"].tolist()
            assert sorted(indices) == samples
            assert group["vector_indices"].tolist() == [vector_ids[i] for i in indices]
            analysis = group["analysis"]
            assert analysis.vector_scores.tolist() == pytest.approx(
                [scores[i] for i in indices]
            )
            assert analysis.score == pytest.approx(
                np.mean([scores[i] for i in samples])
            )
        monkeypatch.setattr(
            tool, "analyse", lambda *args: pytest.fail("completed group recomputed")
        )
        assert analyzer.analyze_in_table(source).count() == 4
