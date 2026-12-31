import subprocess

import numpy as np
import pytest
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import goldener
from goldener.clusterize import (
    GoldClusteringTool,
    GoldRandomClusteringTool,
    GoldSKLearnClusteringTool,
)
from goldener.do import GoldTool
from goldener.labelize import GoldKnnLabelPredictionTool
from goldener.match import GoldMMDMatchingTool
from goldener.profile import (
    GoldExtrapolator,
    GoldLinearExtrapolator,
    GoldMemoryEstimator,
    GoldQuadraticExtrapolator,
    MemoryEstimationResult,
    get_ru_maxrss_bytes,
)
from goldener.reduce import GoldSKLearnReductionTool
from goldener.vectorize import GoldTensorVectorizationTool


class _StubQuadraticTool(GoldClusteringTool):
    @property
    def memory_extrapolator(self) -> GoldExtrapolator:
        return GoldQuadraticExtrapolator()

    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        return torch.zeros(len(x), dtype=torch.int64)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(x), dtype=torch.int64)


def _same_random_state(left: dict, right: dict) -> bool:
    return bool(
        left["bit_generator"] == right["bit_generator"]
        and np.array_equal(left["state"]["key"], right["state"]["key"])
        and left["state"]["pos"] == right["state"]["pos"]
        and left["has_gauss"] == right["has_gauss"]
        and left["gauss"] == right["gauss"]
    )


class TestGoldExtrapolator:
    def test_root_exports_and_all(self):
        expected = {
            "GoldTool": GoldTool,
            "GoldExtrapolator": GoldExtrapolator,
            "GoldLinearExtrapolator": GoldLinearExtrapolator,
            "GoldQuadraticExtrapolator": GoldQuadraticExtrapolator,
            "MemoryEstimationResult": MemoryEstimationResult,
            "GoldMemoryEstimator": GoldMemoryEstimator,
        }
        for name, obj in expected.items():
            assert getattr(goldener, name) is obj
        assert set(expected) <= set(goldener.__all__)

    def test_get_ru_maxrss_bytes(self, monkeypatch):
        assert get_ru_maxrss_bytes() >= 0
        monkeypatch.setattr("goldener.profile._resource", None)
        assert get_ru_maxrss_bytes() == 0

    def test_compute_r2(self):
        y = np.array([1.0, 2.0, 3.0])
        assert GoldExtrapolator.compute_r2(y, y) == pytest.approx(1.0)
        assert GoldExtrapolator.compute_r2(
            y, np.array([2.0, 2.0, 2.0])
        ) == pytest.approx(0.0)
        const = np.array([5.0, 5.0, 5.0])
        assert GoldExtrapolator.compute_r2(const, const) == pytest.approx(1.0)
        assert GoldExtrapolator.compute_r2(const, np.array([5.0, 6.0, 5.0])) == 0.0

    @pytest.mark.parametrize(
        (
            "extrapolator_cls",
            "x_vals",
            "y_vals",
            "target_x",
            "expected_y",
            "budget",
            "expected_x",
        ),
        [
            pytest.param(
                GoldLinearExtrapolator,
                (100, 200, 400, 800),
                (1_500, 2_500, 4_500, 8_500),
                2_000,
                20_500.0,
                10_500.0,
                1_000,
                id="linear_exact",
            ),
            pytest.param(
                GoldQuadraticExtrapolator,
                (100, 200, 400, 800),
                (22_000, 84_000, 328_000, 1_296_000),
                1_000,
                2_020_000.0,
                510_000.0,
                500,
                id="quadratic_exact",
            ),
            pytest.param(
                GoldQuadraticExtrapolator,
                (100, 200, 400),
                (1_500, 2_500, 4_500),
                1_000,
                10_500.0,
                6_500.0,
                600,
                id="quadratic_reduces_to_linear",
            ),
        ],
    )
    def test_fit_predict_and_solve(
        self,
        extrapolator_cls,
        x_vals,
        y_vals,
        target_x,
        expected_y,
        budget,
        expected_x,
    ):
        extrapolator = extrapolator_cls()
        with pytest.raises(RuntimeError, match="must be fitted"):
            extrapolator.predict(target_x)
        with pytest.raises(RuntimeError, match="must be fitted"):
            extrapolator.solve(budget)

        r2 = extrapolator.fit(x_vals, y_vals)

        assert r2 == pytest.approx(1.0, abs=1e-9)
        assert extrapolator.r2_score == pytest.approx(1.0, abs=1e-9)
        assert extrapolator.predict(target_x) == pytest.approx(expected_y, rel=1e-6)
        assert extrapolator.solve(budget) == expected_x
        assert extrapolator.solve(1.0) == 0

    @pytest.mark.parametrize(
        "extrapolator_cls",
        [GoldLinearExtrapolator, GoldQuadraticExtrapolator],
        ids=["linear", "quadratic"],
    )
    def test_flat_curve_is_unbounded(self, extrapolator_cls):
        extrapolator = extrapolator_cls()
        r2 = extrapolator.fit((100, 200, 400), (500, 500, 500))

        assert r2 == pytest.approx(1.0)
        assert extrapolator.predict(10_000) == pytest.approx(500.0)
        assert extrapolator.solve(1_000.0) is None
        assert extrapolator.solve(400.0) == 0

    @pytest.mark.parametrize(
        ("extrapolator_cls", "x_vals", "y_vals", "match"),
        [
            pytest.param(
                GoldLinearExtrapolator,
                (100, 200),
                (100,),
                "same length",
                id="mismatched_lengths",
            ),
            pytest.param(
                GoldLinearExtrapolator,
                (100,),
                (100,),
                "At least 2 distinct",
                id="linear_single_point",
            ),
            pytest.param(
                GoldLinearExtrapolator,
                (100, 100),
                (100, 200),
                "At least 2 distinct",
                id="linear_dup",
            ),
            pytest.param(
                GoldQuadraticExtrapolator,
                (100, 200),
                (100, 400),
                "At least 3 distinct",
                id="quadratic_two_points",
            ),
            pytest.param(
                GoldLinearExtrapolator,
                (0, 100),
                (100, 200),
                "positive",
                id="non_positive_x",
            ),
            pytest.param(
                GoldLinearExtrapolator,
                (100, 200),
                (100.0, float("nan")),
                "finite",
                id="nan_y",
            ),
            pytest.param(
                GoldLinearExtrapolator,
                (100, 200),
                (100.0, -5.0),
                "nonnegative",
                id="negative_y",
            ),
        ],
    )
    def test_invalid_inputs_raise_value_error(
        self, extrapolator_cls, x_vals, y_vals, match
    ):
        with pytest.raises(ValueError, match=match):
            extrapolator_cls().fit(x_vals, y_vals)


class TestGoldToolDefaults:
    @pytest.mark.parametrize(
        "tool",
        [
            pytest.param(GoldSKLearnReductionTool(PCA(n_components=2)), id="reduction"),
            pytest.param(GoldTensorVectorizationTool(), id="vectorization"),
            pytest.param(GoldKnnLabelPredictionTool(k=3), id="labelize"),
            pytest.param(GoldMMDMatchingTool(), id="match"),
        ],
    )
    def test_non_clustering_tools_raise_not_implemented(self, tool):
        assert isinstance(tool, GoldTool)
        with pytest.raises(NotImplementedError):
            _ = tool.memory_extrapolator
        with pytest.raises(NotImplementedError):
            _ = tool.default_probe_sizes
        with pytest.raises(NotImplementedError):
            tool.run_memory_probe(torch.randn(8, 4))


class TestGoldMemoryEstimator:
    @pytest.mark.parametrize(
        ("init_kwargs", "match"),
        [
            pytest.param({"r2_threshold": 0.0}, "r2_threshold", id="zero_r2"),
            pytest.param({"r2_threshold": 1.5}, "r2_threshold", id="gt_one_r2"),
            pytest.param({"max_probe_time_s": 0.0}, "max_probe_time_s", id="zero_time"),
        ],
    )
    def test_init_validation(self, init_kwargs, match):
        with pytest.raises(ValueError, match=match):
            GoldMemoryEstimator(**init_kwargs)

    @pytest.mark.parametrize(
        ("call_kwargs", "match"),
        [
            pytest.param({"input_shape": (0, 8)}, "input_shape", id="zero_rows"),
            pytest.param({"input_shape": (100, -1)}, "input_shape", id="neg_dim"),
            pytest.param(
                {"available_ram_bytes": 0}, "available_ram_bytes", id="zero_ram"
            ),
            pytest.param(
                {"available_vram_bytes": -5}, "available_vram_bytes", id="neg_vram"
            ),
            pytest.param({"probe_sizes": ()}, "probe_sizes", id="empty_probes"),
            pytest.param({"probe_sizes": (0, 10)}, "probe_sizes", id="zero_probe"),
            pytest.param(
                {"probe_sizes": (10, 200), "input_shape": (100, 8)},
                "must be within",
                id="probe_exceeds_b",
            ),
            pytest.param(
                {"probe_sizes": (5, 20), "n_clusters": 10},
                "must be within",
                id="probe_below_n_clusters",
            ),
            pytest.param(
                {"probe_sizes": (50,)},
                "At least 2 distinct probe sizes",
                id="too_few_probes",
            ),
            pytest.param(
                {
                    "tool": _StubQuadraticTool(),
                    "input_shape": (11, 8),
                    "probe_sizes": (10, 11),
                },
                "At least 3 distinct probe sizes",
                id="quadratic_too_few_probes",
            ),
        ],
    )
    def test_estimate_input_validation(self, call_kwargs, match):
        estimator = GoldMemoryEstimator(isolate_probes=False)
        base = {
            "tool": GoldRandomClusteringTool(0),
            "input_shape": (1_000, 8),
            "available_ram_bytes": 10_000,
            "n_clusters": 2,
        }
        base.update(call_kwargs)
        with pytest.raises(ValueError, match=match):
            estimator.estimate(**base)

    @pytest.mark.parametrize(
        ("tool", "ram_fn", "input_shape", "budget", "expected_chunk"),
        [
            pytest.param(
                GoldRandomClusteringTool(0),
                lambda n: 1_000 + 100 * n,
                (10_000, 16),
                2_000_000,
                None,
                id="linear_full_fits",
            ),
            pytest.param(
                GoldRandomClusteringTool(0),
                lambda n: 1_000 + 100 * n,
                (10_000, 16),
                251_000,
                2_500,
                id="linear_requires_chunking",
            ),
            pytest.param(
                _StubQuadraticTool(),
                lambda n: 1_000 + 2 * n * n,
                (5_000, 16),
                2_001_000,
                1_000,
                id="quadratic_requires_chunking",
            ),
        ],
    )
    def test_confident_extrapolation_and_reusable_estimator(
        self, monkeypatch, tool, ram_fn, input_shape, budget, expected_chunk
    ):
        monkeypatch.setattr(
            GoldMemoryEstimator,
            "_measure_single_probe",
            staticmethod(
                lambda tool, n, feature_dim, measure_vram, tool_kwargs: (
                    ram_fn(n),
                    None,
                )
            ),
        )
        estimator = GoldMemoryEstimator(isolate_probes=False)
        result = estimator.estimate(
            tool=tool,
            input_shape=input_shape,
            available_ram_bytes=budget,
            probe_sizes=(100, 200, 400, 800),
            n_clusters=10,
        )

        assert result.available_ram_bytes == budget
        assert result.available_vram_bytes is None
        assert result.is_confident is True
        assert result.r2_score == pytest.approx(1.0, abs=1e-6)
        assert result.estimated_full_ram_bytes == ram_fn(input_shape[0])
        assert result.estimated_full_vram_bytes is None
        assert result.measured_vram_bytes is None
        assert result.recommended_chunk_size == expected_chunk

    def test_low_r2_marks_not_confident_and_warns(self, monkeypatch, caplog):
        noisy = {100: 10_000, 200: 90_000, 400: 20_000}
        monkeypatch.setattr(
            GoldMemoryEstimator,
            "_measure_single_probe",
            staticmethod(
                lambda tool, n, feature_dim, measure_vram, tool_kwargs: (noisy[n], None)
            ),
        )
        estimator = GoldMemoryEstimator(r2_threshold=0.99, isolate_probes=False)

        with caplog.at_level("WARNING", logger="goldener.profile"):
            result = estimator.estimate(
                tool=GoldRandomClusteringTool(0),
                input_shape=(1_000, 16),
                available_ram_bytes=200_000,
                probe_sizes=(100, 200, 400),
                n_clusters=10,
            )

        assert result.is_confident is False
        assert result.r2_score < 0.99
        assert result.probe_sizes == (100, 200, 400)
        assert "below r2_threshold" in caplog.text

    @pytest.mark.parametrize(
        ("probe_sizes", "ram_fn", "budget", "match"),
        [
            pytest.param(
                (10, 20, 40),
                lambda n: 100 * n,
                500,
                "No chunk size at least 10 fits the provided memory budget.",
                id="confident_fit_below_n_clusters",
            ),
            pytest.param(
                (10, 100, 200),
                lambda n: 50_000 + 10 * n,
                10_000,
                "No chunk size at least 10 fits the provided memory budget.",
                id="smallest_probe_at_n_clusters_exceeds_budget",
            ),
        ],
    )
    def test_infeasible_budget_raises_runtime_error(
        self, monkeypatch, probe_sizes, ram_fn, budget, match
    ):
        monkeypatch.setattr(
            GoldMemoryEstimator,
            "_measure_single_probe",
            staticmethod(
                lambda tool, n, feature_dim, measure_vram, tool_kwargs: (
                    ram_fn(n),
                    None,
                )
            ),
        )
        estimator = GoldMemoryEstimator(isolate_probes=False)
        with pytest.raises(RuntimeError, match=match):
            estimator.estimate(
                tool=GoldRandomClusteringTool(0),
                input_shape=(1_000, 8),
                available_ram_bytes=budget,
                probe_sizes=probe_sizes,
                n_clusters=10,
            )

    @pytest.mark.parametrize(
        "oom_exc",
        [MemoryError, torch.cuda.OutOfMemoryError],
        ids=["ram_oom", "cuda_oom"],
    )
    def test_in_process_oom_caught_and_fails_fast(self, monkeypatch, oom_exc):
        empty_cache_calls = {"count": 0}
        if oom_exc is torch.cuda.OutOfMemoryError:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            monkeypatch.setattr(
                torch.cuda,
                "empty_cache",
                lambda: empty_cache_calls.__setitem__(
                    "count", empty_cache_calls["count"] + 1
                ),
            )

        def fake_probe(tool, n, feature_dim, measure_vram, tool_kwargs):
            if n >= 200:
                raise oom_exc("simulated OOM")
            return 10_000, None

        monkeypatch.setattr(
            GoldMemoryEstimator,
            "_measure_single_probe",
            staticmethod(fake_probe),
        )
        estimator = GoldMemoryEstimator(isolate_probes=False)

        with pytest.raises(RuntimeError, match="only 1 probe"):
            estimator.estimate(
                tool=GoldRandomClusteringTool(0),
                input_shape=(1_000, 8),
                available_ram_bytes=500_000,
                probe_sizes=(100, 200, 400),
                n_clusters=10,
            )
        if oom_exc is torch.cuda.OutOfMemoryError:
            assert empty_cache_calls["count"] == 1

    @pytest.mark.parametrize(
        "isolate_probes",
        [True, False],
        ids=["subprocess", "in_process"],
    )
    def test_real_probing_paths_and_random_state_preservation(self, isolate_probes):
        tool = GoldSKLearnClusteringTool(KMeans(n_clusters=2, n_init=1), random_state=7)
        initial_state = tool.random_state
        assert initial_state is not None

        estimator = GoldMemoryEstimator(
            max_probe_time_s=60.0,
            isolate_probes=isolate_probes,
        )
        result = estimator.estimate(
            tool=tool,
            input_shape=(64, 8),
            available_ram_bytes=2 * 1024**3,
            probe_sizes=(16, 32),
            n_clusters=2,
        )

        assert result.probe_sizes == (16, 32)
        assert len(result.measured_ram_bytes) == 2
        assert all(val >= 0 for val in result.measured_ram_bytes)
        assert result.recommended_chunk_size is None
        assert tool.random_state is not None
        assert _same_random_state(tool.random_state, initial_state)

    def test_max_probe_time_guard_stops_probing_early(self, monkeypatch):
        probed: list[int] = []
        clock = {"now": 0.0}

        def fake_probe(tool, n, feature_dim, measure_vram, tool_kwargs):
            probed.append(n)
            clock["now"] += 3.0
            return 1_000 + 10 * n, None

        monkeypatch.setattr("goldener.profile.time.perf_counter", lambda: clock["now"])
        monkeypatch.setattr(
            GoldMemoryEstimator,
            "_measure_single_probe",
            staticmethod(fake_probe),
        )

        estimator = GoldMemoryEstimator(max_probe_time_s=5.0, isolate_probes=False)
        result = estimator.estimate(
            tool=GoldRandomClusteringTool(0),
            input_shape=(10_000, 8),
            available_ram_bytes=10_000_000,
            probe_sizes=(100, 200, 400, 800),
            n_clusters=10,
        )

        assert probed == [100, 200]
        assert result.probe_sizes == (100, 200)
        assert result.recommended_chunk_size is None

    def test_vram_budget_with_mocked_cuda_and_cpu_skip_warning(
        self, monkeypatch, caplog
    ):
        vram_state = {"peak": 0}

        class _CudaStubTool(GoldClusteringTool):
            def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
                vram_state["peak"] = 1_000 + 500 * len(x)
                return torch.zeros(len(x), dtype=torch.int64)

            def predict(self, x: torch.Tensor) -> torch.Tensor:
                return torch.zeros(len(x), dtype=torch.int64)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 1_000)
        monkeypatch.setattr(
            torch.cuda, "max_memory_allocated", lambda: vram_state["peak"]
        )

        estimator = GoldMemoryEstimator(isolate_probes=False)
        result = estimator.estimate(
            tool=_CudaStubTool(),
            input_shape=(2_000, 8),
            available_ram_bytes=10 * 1024**3,
            available_vram_bytes=250_000,
            probe_sizes=(100, 400),
            n_clusters=10,
        )

        assert result.is_confident is True
        assert result.available_vram_bytes == 250_000
        assert result.measured_vram_bytes == (50_000, 200_000)
        assert result.estimated_full_vram_bytes == 1_000_000
        assert result.recommended_chunk_size == 500

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        caplog.clear()
        with caplog.at_level("WARNING", logger="goldener.torch_utils"):
            cpu_result = estimator.estimate(
                tool=_CudaStubTool(),
                input_shape=(64, 8),
                available_ram_bytes=10 * 1024**3,
                available_vram_bytes=250_000,
                probe_sizes=(16, 32),
                n_clusters=10,
            )

        assert cpu_result.measured_vram_bytes is None
        assert cpu_result.estimated_full_vram_bytes is None
        assert "CUDA is not available" in caplog.text

    def test_default_probes_filtered_by_min_chunk_size(self, monkeypatch):
        probed: list[int] = []

        def fake_probe(tool, n, feature_dim, measure_vram, tool_kwargs):
            probed.append(n)
            return 1_000 + 10 * n, None

        monkeypatch.setattr(
            GoldMemoryEstimator,
            "_measure_single_probe",
            staticmethod(fake_probe),
        )
        result = GoldMemoryEstimator(isolate_probes=False).estimate(
            tool=GoldRandomClusteringTool(0),
            input_shape=(10_000, 8),
            available_ram_bytes=10_000_000,
            n_clusters=300,
        )

        assert probed == [512, 1024, 2048]
        assert result.probe_sizes == (512, 1024, 2048)

    @pytest.mark.parametrize(
        ("returncode", "stderr", "expect_oom"),
        [
            pytest.param(1, b"ValueError: bad tool config", False, id="tool_error"),
            pytest.param(-9, b"", True, id="sigkill_oom"),
            pytest.param(137, b"Killed", True, id="exit_137_oom"),
        ],
    )
    def test_subprocess_exit_code_classification(
        self, monkeypatch, returncode, stderr, expect_oom
    ):
        monkeypatch.setattr(
            "goldener.profile.subprocess.run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args=[], returncode=returncode, stdout=b"", stderr=stderr
            ),
        )
        estimator = GoldMemoryEstimator(isolate_probes=True)
        tool = GoldRandomClusteringTool(0)

        if expect_oom:
            ram_b, vram_b, oom, timed_out = estimator._probe_subprocess(
                tool=tool,
                n=64,
                feature_dim=8,
                measure_vram=False,
                tool_kwargs={"n_clusters": 2},
                timeout_s=10.0,
            )
            assert (ram_b, vram_b, oom, timed_out) == (None, None, True, False)
        else:
            with pytest.raises(RuntimeError, match="bad tool config"):
                estimator._probe_subprocess(
                    tool=tool,
                    n=64,
                    feature_dim=8,
                    measure_vram=False,
                    tool_kwargs={"n_clusters": 2},
                    timeout_s=10.0,
                )
