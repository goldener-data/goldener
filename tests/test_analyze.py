import json
from unittest.mock import DEFAULT, Mock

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
        "mode,preds,expected",
        [
            pytest.param("loss", [0.2, 0.8], [0.2, 0.8], id="loss"),
            pytest.param(
                "probability", [[0.9, 0.2], [0.1, 0.6]], [0.1, 0.4], id="uncertainty"
            ),
        ],
    )
    def test_scores_without_targets(self, mode, preds, expected):
        tool = GoldHardPredictionAnalysisTool(mode, include_non_target=False)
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
            pytest.param([], "analyses must not be empty", id="empty"),
            pytest.param(
                [{"mode": "loss"}, {"mode": "probability"}],
                "same mode",
                id="mixed-modes",
            ),
            *[
                pytest.param(
                    [
                        {"mode": "probability"},
                        {"mode": "probability", key: torch.tensor([0.3])},
                    ],
                    key,
                    id=f"partial-{key}",
                )
                for key in ("min_target_probability", "max_non_target_probability")
            ],
        ],
    )
    def test_incompatible_analysis_chunks(self, chunks, message):
        analyses = [
            PredictionAnalysis.from_scores(torch.tensor([0.7]), **kwargs)
            for kwargs in chunks
        ]
        with pytest.raises(ValueError, match=message):
            PredictionAnalysis.from_analyses(analyses)


def _analysis_source(rows, as_table):
    return pxt.create_table("unit_test.source", source=rows) if as_table else rows


class TestGoldPredictionAnalyzer:
    @pytest.mark.parametrize(
        "options,match",
        [
            *[
                pytest.param({key: 0}, f"{key} must be a positive integer", id=key)
                for key in ("chunk", "batch_size", "max_batches", "min_pxt_insert_size")
            ],
            *[
                pytest.param({key: -1}, f"{key} must be a nonnegative integer", id=key)
                for key in ("num_workers", "random_state")
            ],
            pytest.param(
                {"analysis_key": "idx_vector"},
                "analysis_key=.*identity column",
                id="identity",
            ),
            pytest.param(
                {"target_key": "performance"},
                "share the same column name.*performance",
                id="target-prediction",
            ),
        ],
    )
    def test_invalid_configuration(self, options, match):
        with pytest.raises(ValueError, match=match):
            GoldPredictionAnalyzer(
                "unit_test.analysis", GoldHardPredictionAnalysisTool(), **options
            )

    def test_distribution_cannot_be_enabled(self):
        tool = GoldHardPredictionAnalysisTool()
        with pytest.raises(NotImplementedError, match="Distributed processing"):
            GoldPredictionAnalyzer("unit_test.analysis", tool, distribute=True)
        analyzer = GoldPredictionAnalyzer("unit_test.analysis", tool)
        with pytest.raises(NotImplementedError, match="Distributed processing"):
            analyzer.distribute = True
        assert analyzer.distribute is False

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
        self, pxt_unit_test_dir, as_table, prediction, with_target, expected
    ):
        row = dict(
            idx=1,
            idx_vector=5,
            note="retained",
            features=np.ones(3, dtype=np.float32),
            pred=np.array(prediction, dtype=np.float32),
        )
        if with_target:
            row["truth"] = np.array([1, 0], dtype=np.int64)
        source = _analysis_source([row], as_table)
        analyzer = GoldPredictionAnalyzer(
            "unit_test.inferred",
            GoldHardPredictionAnalysisTool("probability"),
            vectorized_key="features",
            prediction_key="pred",
            target_key="truth" if with_target else None,
            cluster_key=None,
            analysis_key="severity",
            to_keep_schema={"note": pxt.String},
            include_vectorized_in_table=as_table,
        )
        table = analyzer.analyze_in_table(source)
        (stored,) = table.select().collect()
        for key, value in row.items():
            np.testing.assert_array_equal(stored[key], value)
        (group,) = analyzer.get_prediction_analyses(table, analysis_key="severity")
        analysis = group["analysis"]
        assert analysis.score == pytest.approx(expected)
        if with_target:
            torch.testing.assert_close(
                analysis.min_target_probability, torch.tensor([0.2])
            )
            torch.testing.assert_close(
                analysis.max_non_target_probability, torch.tensor([0.7])
            )
        else:
            assert analysis.min_target_probability is None
            assert analysis.max_non_target_probability is None

    @pytest.mark.parametrize("drop_table", [False, True], ids=["keep", "drop"])
    def test_dataset_keeps_losses_and_generated_indices(
        self, pxt_unit_test_dir, drop_table
    ):
        def collate(losses):
            return {
                "vectorized": torch.ones(len(losses), 3),
                "performance": torch.tensor(losses),
            }

        analyzer = GoldPredictionAnalyzer(
            "unit_test.losses",
            GoldHardPredictionAnalysisTool(),
            cluster_key=None,
            drop_table=drop_table,
            collate_fn=collate,
            batch_size=1,
        )
        dataset = analyzer.analyze_in_dataset([0.3, 0.7])
        table = pxt.get_table(analyzer.table_path, if_not_exists="ignore")
        assert (table is None) == drop_table
        samples = list(dataset)
        assert [(s["idx"], s["idx_vector"]) for s in samples] == [(0, 0), (1, 1)]
        assert [s["performance"] for s in samples] == pytest.approx([0.3, 0.7])
        for sample in samples:
            analysis = sample["analysis"]["analysis"]
            assert analysis["vector_scores"] == pytest.approx([0.3, 0.7])
            assert analysis["score"] == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "as_table,label_key,cluster_key,expected",
        [
            pytest.param(False, None, None, [[0, 1, 2, 3]], id="dataset-partial-group"),
            pytest.param(False, "category", None, [[0, 2, 3], [1]], id="label"),
            pytest.param(False, None, "cluster", [[0, 1, 2], [3]], id="cluster"),
            pytest.param(
                True, "category", "cluster", [[0, 2], [1], [3]], id="label-cluster"
            ),
            pytest.param(True, None, None, [[0, 1, 2, 3]], id="table-partial-group"),
        ],
    )
    def test_analysis_resumes_by_group(
        self, pxt_unit_test_dir, as_table, label_key, cluster_key, expected, monkeypatch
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
        source = _analysis_source(rows, as_table)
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
        inputs = {"vectorized", "performance"}
        assert inputs.intersection(result.columns()) == (set() if as_table else inputs)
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

    @pytest.mark.parametrize(
        "allow_existing,primary_key,row,match",
        [
            pytest.param(
                False,
                "idx_vector",
                {"idx": 1, "idx_vector": 2},
                "already exists.*allow_existing",
                id="disallowed",
            ),
            pytest.param(
                True,
                "idx",
                {"idx": 1, "idx_vector": 2},
                "primary keys.*idx_vector",
                id="wrong-key",
            ),
            pytest.param(
                True,
                "idx_vector",
                {"idx_vector": 2},
                "missing required keys.*idx",
                id="missing-sample-id",
            ),
        ],
    )
    def test_rejects_incompatible_table(
        self, pxt_unit_test_dir, allow_existing, primary_key, row, match
    ):
        analyzer = GoldPredictionAnalyzer(
            "unit_test.existing",
            GoldHardPredictionAnalysisTool(),
            cluster_key=None,
            allow_existing=allow_existing,
        )
        pxt.create_table(analyzer.table_path, source=[row], primary_key=primary_key)
        with pytest.raises(ValueError, match=match):
            analyzer.setup_analysis_table([])

    @pytest.mark.parametrize(
        "as_table,row,match",
        [
            pytest.param(
                True,
                {"idx": 0, "idx_vector": 1},
                "required column vectorized",
                id="table-missing-vector",
            ),
            pytest.param(
                False,
                {"performance": 0.5},
                "required column vectorized",
                id="dataset-missing-vector",
            ),
            pytest.param(
                False,
                {"vectorized": torch.ones(2), "performance": torch.ones(2)},
                "performance must be a 1D",
                id="multi-value-loss",
            ),
            pytest.param(
                False,
                {
                    "vectorized": torch.ones(2),
                    "performance": 0.5,
                    "idx": 1,
                    "idx_vector": 1.5,
                },
                "idx_vector must be a 1D integer",
                id="fractional-id",
            ),
        ],
    )
    def test_rejects_invalid_source(self, pxt_unit_test_dir, as_table, row, match):
        analyzer = GoldPredictionAnalyzer(
            "unit_test.invalid", GoldHardPredictionAnalysisTool(), cluster_key=None
        )
        source = _analysis_source([row], as_table)
        with pytest.raises(ValueError, match=match):
            analyzer.setup_analysis_table(source)

    @pytest.fixture
    def grouped_losses(self):
        return [
            {
                "idx": sample,
                "idx_vector": i,
                "vectorized": torch.ones(2),
                "performance": loss,
                "cluster": cluster,
                "category": label,
            }
            for i, (sample, label, cluster, loss) in enumerate(
                [
                    (4, "a", 0, 0.25),
                    (4, "a", 0, 0.75),
                    (8, "b", 1, 1.0),
                    (9, "a", 1, 0.125),
                ]
            )
        ]

    def test_repairs_different_missing_inputs_in_one_batch(
        self, pxt_unit_test_dir, grouped_losses
    ):
        analyzer = GoldPredictionAnalyzer(
            "unit_test.repair", GoldHardPredictionAnalysisTool(), batch_size=2
        )
        source = grouped_losses[:2]
        staged = analyzer.setup_analysis_table(source)
        staged.where(staged.idx_vector == 0).update({"vectorized": None})
        staged.where(staged.idx_vector == 1).update({"performance": None})
        source[0]["performance"] = 1.0
        source[1]["vectorized"] = torch.zeros(2)

        repaired = analyzer.setup_analysis_table(source)
        rows = sorted(repaired.collect(), key=lambda row: row["idx_vector"])
        assert [row["performance"] for row in rows] == [0.25, 0.75]
        for row in rows:
            np.testing.assert_array_equal(row["vectorized"], [1.0, 1.0])

    def test_interrupted_analysis_resumes_only_pending_groups(
        self, pxt_unit_test_dir, grouped_losses
    ):
        tool = GoldHardPredictionAnalysisTool()
        first = GoldPredictionAnalyzer("unit_test.interrupted", tool, chunk=1)
        staged = first.setup_analysis_table(grouped_losses)
        assert staged.count() == 4
        assert first.get_prediction_analyses(staged) == []

        tool.analyse = Mock(
            wraps=tool.analyse,
            side_effect=[DEFAULT, DEFAULT, DEFAULT, RuntimeError("interrupted")],
        )
        with pytest.raises(RuntimeError, match="interrupted"):
            first.analyze_in_table(grouped_losses)
        (saved,) = first.get_prediction_analyses(staged)
        assert saved["sample_indices"].tolist() == [4, 4]
        assert sorted(saved["vector_indices"].tolist()) == [0, 1]

        resumed_tool = GoldHardPredictionAnalysisTool()
        resumed_tool.analyse = Mock(wraps=resumed_tool.analyse)
        resumed = GoldPredictionAnalyzer(first.table_path, resumed_tool, chunk=1)
        completed = resumed.analyze_in_table(grouped_losses)
        resumed_losses = [
            call.args[1].item() for call in resumed_tool.analyse.call_args_list
        ]
        assert sorted(resumed_losses) == [0.125, 1.0]
        groups = resumed.get_prediction_analyses(completed)
        assert [group["analysis"].score for group in groups] == [0.5625, 0.5]

    @pytest.fixture
    def analyzed_groups(self, pxt_unit_test_dir, grouped_losses):
        analyzer = GoldPredictionAnalyzer(
            "unit_test.groups", GoldHardPredictionAnalysisTool(), label_key="category"
        )
        return analyzer.analyze_in_table(grouped_losses)

    @pytest.mark.parametrize(
        "options,expected",
        [
            pytest.param(
                {"label_key": "category", "label": "a"}, [[0, 1], [3]], id="label"
            ),
            pytest.param(
                {"cluster_key": "cluster", "cluster_idx": 1}, [[2], [3]], id="cluster"
            ),
            pytest.param(
                {"sort_by": "variance", "k": 1}, [[0, 1]], id="highest-variance"
            ),
            pytest.param({"threshold": 0.5}, [[2], [0, 1]], id="at-least"),
            pytest.param(
                {"threshold": 0.5, "best": False}, [[3], [0, 1]], id="at-most-ascending"
            ),
            pytest.param({"k": 0}, [], id="zero-limit"),
        ],
    )
    def test_retrieve_groups(self, analyzed_groups, options, expected):
        groups = GoldPredictionAnalyzer.get_prediction_analyses(
            analyzed_groups, **options
        )
        assert [group["vector_indices"].tolist() for group in groups] == expected

    @pytest.mark.parametrize(
        "options,match",
        [
            pytest.param(
                {"label": "a"}, "label_key must be provided", id="missing-label-key"
            ),
            pytest.param(
                {"cluster_idx": 0},
                "cluster_key must be provided",
                id="missing-cluster-key",
            ),
            pytest.param(
                {"sort_by": "unknown"}, "Invalid sort_by", id="unknown-metric"
            ),
            pytest.param(
                {"threshold": float("nan")},
                "threshold must be finite",
                id="nonfinite-threshold",
            ),
            pytest.param({"k": -1}, "k must be a nonnegative", id="negative-limit"),
        ],
    )
    def test_rejects_invalid_retrieval_options(self, analyzed_groups, options, match):
        with pytest.raises(ValueError, match=match):
            GoldPredictionAnalyzer.get_prediction_analyses(analyzed_groups, **options)


class TestPredictionAnalysis:
    @staticmethod
    def _analysis_with_missing_probabilities() -> PredictionAnalysis:
        return PredictionAnalysis.from_scores(
            scores=torch.tensor([0.25, 0.5]),
            mode="target",
            min_target_probability=torch.tensor([0.5, float("nan")]),
            max_non_target_probability=torch.tensor([float("nan"), 0.25]),
        )

    def test_to_dict_replaces_missing_probabilities_by_none(self) -> None:
        analysis = self._analysis_with_missing_probabilities()

        as_dict = analysis.to_dict()

        assert as_dict["min_target_probability"] == [0.5, None]
        assert as_dict["max_non_target_probability"] == [None, 0.25]
        json.dumps(as_dict, allow_nan=False)

    def test_from_dict_restores_missing_probabilities(self) -> None:
        analysis = self._analysis_with_missing_probabilities()

        restored = PredictionAnalysis.from_dict(analysis.to_dict())

        torch.testing.assert_close(
            restored.min_target_probability,
            analysis.min_target_probability,
            equal_nan=True,
        )
        torch.testing.assert_close(
            restored.max_non_target_probability,
            analysis.max_non_target_probability,
            equal_nan=True,
        )

    def test_to_dict_can_be_stored_in_a_json_column(self, pxt_unit_test_dir) -> None:
        analysis = self._analysis_with_missing_probabilities()
        table = pxt.create_table("unit_test.analysis", {"analysis": pxt.Json})

        table.insert([{"analysis": analysis.to_dict()}])

        stored = table.select(table.analysis).collect()[0]["analysis"]
        assert stored["min_target_probability"] == [0.5, None]
        assert stored["max_non_target_probability"] == [None, 0.25]
