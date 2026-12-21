"""Resource profiling and memory estimation for Goldener tools.

This module provides general parametric extrapolators, the `GoldTool` profiling
interface, and `GoldMemoryEstimator` to estimate peak RAM and CUDA VRAM usage and
recommend safe chunk sizes (`chunk`) for `GoldDoer` pipelines. Future time-estimation
utilities can also live in this module.

- `GoldExtrapolator` is the abstract base class for parametric scaling curves (`x -> y`),
  implemented by `GoldLinearExtrapolator` (OLS) and `GoldQuadraticExtrapolator` (NNLS).
- `GoldTool` is the base class for Goldener tensor computation tools, exposing optional
  profiling hooks (`memory_extrapolator`, `default_probe_sizes`, `run_memory_probe`,
  `min_chunk_size`) that default to `NotImplementedError` until implemented.
- `MemoryEstimationResult` holds the budgets, extrapolated peak usage, recommended chunk
  size, $R^2$ confidence diagnostics, and raw probe measurements.
- `GoldMemoryEstimator` probes a `GoldTool` on synthetic `torch.float32` inputs, fits its
  extrapolator, and recommends a chunk size for caller-supplied memory budgets.
- `get_ru_maxrss_bytes` returns the current process's kernel peak RSS on Unix systems.
"""

import copy
import gc
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from scipy.optimize import nnls

from goldener.torch_utils import check_cuda_available
from goldener.utils import validate_scalar


logger = getLogger(__name__)

_resource: Any = None
try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows
    logger.warning(
        "The Unix `resource` module is unavailable on this platform; peak RSS "
        "estimation will rely solely on periodic `psutil` polling and may miss "
        "brief allocation spikes."
    )


def get_ru_maxrss_bytes() -> int:
    """Return the current process's kernel peak RSS (high-water mark) in bytes.

    Reads `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` on Unix systems
    (converting KiB to bytes on Linux and preserving bytes on macOS). On platforms
    without the Unix `resource` module (such as Windows), returns `0`, in which case
    peak RSS tracking relies solely on periodic `psutil` polling.

    Returns:
        Kernel peak resident set size in bytes on Unix, or `0` when `resource` is
        unavailable.
    """
    if _resource is None:
        return 0
    raw = int(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


class GoldExtrapolator(ABC):
    """Abstract base class for parametric scaling extrapolators mapping `x -> y`.

    Subclasses fit a scaling curve to measured `(x, y)` pairs (for example, sample count
    versus peak memory bytes or execution time), store the fitted parameters and `r2_score`
    as instance attributes, and expose `predict` and `solve_for_target` methods.

    Attributes:
        r2_score: Coefficient of determination ($R^2$) from the most recent `fit` call,
            or `None` before fitting.
    """

    def __init__(self) -> None:
        """Initialize an unfitted extrapolator."""
        self.r2_score: float | None = None

    @property
    @abstractmethod
    def min_points(self) -> int:
        """Minimum number of distinct `x` values required to fit this extrapolator."""

    @staticmethod
    def compute_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute the coefficient of determination ($R^2$) between observed and fitted values.

        Args:
            y_true: Observed target values.
            y_pred: Predicted target values aligned with `y_true`.

        Returns:
            The $R^2$ score (`1.0` when observed values are constant and residuals are zero).
        """
        ss_res = float(np.sum((y_true - y_pred) ** 2))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        if ss_tot <= 0.0:
            return 1.0 if ss_res <= 1e-12 else 0.0
        return float(1.0 - ss_res / ss_tot)

    def _validate_fit_inputs(
        self,
        x: Sequence[float],
        y: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate `x` and `y` sequences and return float64 NumPy arrays.

        Args:
            x: Positive input coordinates with at least `min_points` distinct values.
            y: Observed values aligned with `x`.

        Returns:
            A pair `(x_arr, y_arr)` of 1D float64 NumPy arrays.

        Raises:
            ValueError: If lengths differ, fewer than `min_points` distinct `x` values
                are provided, or any `x` value is not a finite positive real number.
        """
        if len(x) != len(y):
            raise ValueError("x and y must have the same length.")
        if len(set(x)) < self.min_points:
            raise ValueError(
                f"At least {self.min_points} distinct x values are required to fit "
                f"{self.__class__.__name__}."
            )
        for val in x:
            validate_scalar(
                val,
                "x",
                kind="real",
                require_nonnegative=True,
                allow_zero=False,
            )
        return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)

    @abstractmethod
    def fit(self, x: Sequence[float], y: Sequence[float]) -> float:
        """Fit the extrapolator to measured `(x, y)` pairs.

        Args:
            x: Positive input coordinates with at least `min_points` distinct values.
            y: Observed target values aligned with `x`.

        Returns:
            The coefficient of determination ($R^2$) of the fit.
        """

    @abstractmethod
    def predict(self, x: float) -> float:
        """Predict the target value at coordinate `x`.

        Args:
            x: Input coordinate at which to evaluate the fitted curve.

        Returns:
            Non-negative predicted target value.

        Raises:
            RuntimeError: If called before `fit`.
        """

    @abstractmethod
    def solve_for_target(self, target_y: float) -> int | None:
        """Find the largest integer `x` whose predicted value does not exceed `target_y`.

        Args:
            target_y: Maximum allowed target value (for example, a memory budget in bytes).

        Returns:
            Largest integer `x` with `predict(x) <= target_y`, `0` if even `x = 0` exceeds
            `target_y`, or `None` if the fitted curve is flat/non-increasing.

        Raises:
            RuntimeError: If called before `fit`.
        """


class GoldLinearExtrapolator(GoldExtrapolator):
    """Ordinary least squares linear extrapolator ($y = a_0 + a_1 x$).

    Suited for algorithms whose resource usage scales linearly with input size (such as
    `KMeans`, `MiniBatchKMeans`, and `GoldRandomClusteringTool`).

    Attributes:
        a0: Fitted intercept, or `None` before `fit`.
        a1: Fitted slope, or `None` before `fit`.
        r2_score: Coefficient of determination ($R^2$) from `fit`, or `None` before `fit`.
    """

    def __init__(self) -> None:
        """Initialize an unfitted linear extrapolator."""
        super().__init__()
        self.a0: float | None = None
        self.a1: float | None = None

    @property
    def min_points(self) -> int:
        """Minimum number of distinct `x` values required (`2`)."""
        return 2

    def fit(self, x: Sequence[float], y: Sequence[float]) -> float:
        """Fit $y = a_0 + a_1 x$ by ordinary least squares.

        Args:
            x: Positive input coordinates with at least 2 distinct values.
            y: Observed target values aligned with `x`.

        Returns:
            The $R^2$ score of the linear fit.

        Raises:
            ValueError: If `x` and `y` have invalid lengths or values.
        """
        x_arr, y_arr = self._validate_fit_inputs(x, y)
        slope, intercept = np.polyfit(x_arr, y_arr, 1)
        self.a0 = float(intercept)
        self.a1 = float(slope)
        y_pred = self.a0 + self.a1 * x_arr
        self.r2_score = self.compute_r2(y_arr, y_pred)
        return self.r2_score

    def predict(self, x: float) -> float:
        """Predict `max(0.0, a0 + a1 * x)` for coordinate `x`.

        Args:
            x: Input coordinate to extrapolate at.

        Returns:
            Non-negative predicted value.

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self.a0 is None or self.a1 is None:
            raise RuntimeError("GoldLinearExtrapolator must be fitted before predict.")
        return max(0.0, self.a0 + self.a1 * x)

    def solve_for_target(self, target_y: float) -> int | None:
        """Solve $a_0 + a_1 x \\le \\text{target\\_y}$ for the largest integer `x`.

        Args:
            target_y: Maximum allowed target value.

        Returns:
            Largest integer `x` satisfying the target, `0` if `target_y < a0`, or `None`
            if the fitted slope is non-positive (`a1 <= 1e-12`).

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self.a0 is None or self.a1 is None:
            raise RuntimeError(
                "GoldLinearExtrapolator must be fitted before solve_for_target."
            )
        if target_y < self.a0:
            return 0
        if self.a1 <= 1e-12:
            return None
        return int(math.floor((target_y - self.a0) / self.a1 + 1e-9))


class GoldQuadraticExtrapolator(GoldExtrapolator):
    """Non-negative least squares quadratic extrapolator ($y = a_0 + a_1 x + a_2 x^2$).

    Fits non-negative coefficients ($a_0, a_1, a_2 \\ge 0$) via `scipy.optimize.nnls`.
    Suited for algorithms that allocate $O(n^2)$ structures (such as
    `AgglomerativeClustering` or `SpectralClustering`) while gracefully reducing to linear
    ($a_2 = 0$) when growth is linear.

    Attributes:
        a0: Fitted constant coefficient, or `None` before `fit`.
        a1: Fitted linear coefficient, or `None` before `fit`.
        a2: Fitted quadratic coefficient, or `None` before `fit`.
        r2_score: Coefficient of determination ($R^2$) from `fit`, or `None` before `fit`.
    """

    def __init__(self) -> None:
        """Initialize an unfitted quadratic extrapolator."""
        super().__init__()
        self.a0: float | None = None
        self.a1: float | None = None
        self.a2: float | None = None

    @property
    def min_points(self) -> int:
        """Minimum number of distinct `x` values required (`3`)."""
        return 3

    def fit(self, x: Sequence[float], y: Sequence[float]) -> float:
        """Fit $y = a_0 + a_1 x + a_2 x^2$ with non-negative coefficients via NNLS.

        Scales `x` internally by `max(x)` during NNLS optimization for numerical
        conditioning, then rescales fitted coefficients back to original `x` units.

        Args:
            x: Positive input coordinates with at least 3 distinct values.
            y: Observed target values aligned with `x`.

        Returns:
            The $R^2$ score of the quadratic fit.

        Raises:
            ValueError: If `x` and `y` have invalid lengths or values.
        """
        x_arr, y_arr = self._validate_fit_inputs(x, y)
        scale = float(np.max(x_arr))
        u = x_arr / scale
        design = np.column_stack([np.ones_like(u), u, u**2])
        coeffs, _ = nnls(design, y_arr)
        self.a0 = float(coeffs[0])
        self.a1 = float(coeffs[1] / scale)
        self.a2 = float(coeffs[2] / (scale**2))
        y_pred = self.a0 + self.a1 * x_arr + self.a2 * (x_arr**2)
        self.r2_score = self.compute_r2(y_arr, y_pred)
        return self.r2_score

    def predict(self, x: float) -> float:
        """Predict `max(0.0, a0 + a1 * x + a2 * x**2)` for coordinate `x`.

        Args:
            x: Input coordinate to extrapolate at.

        Returns:
            Non-negative predicted value.

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self.a0 is None or self.a1 is None or self.a2 is None:
            raise RuntimeError(
                "GoldQuadraticExtrapolator must be fitted before predict."
            )
        return max(0.0, self.a0 + self.a1 * x + self.a2 * (x**2))

    def solve_for_target(self, target_y: float) -> int | None:
        """Solve $a_0 + a_1 x + a_2 x^2 \\le \\text{target\\_y}$ for the largest integer `x`.

        Args:
            target_y: Maximum allowed target value.

        Returns:
            Largest integer `x` satisfying the target, `0` if `target_y < a0`, or `None`
            if both `a1` and `a2` are effectively zero.

        Raises:
            RuntimeError: If called before `fit`.
        """
        if self.a0 is None or self.a1 is None or self.a2 is None:
            raise RuntimeError(
                "GoldQuadraticExtrapolator must be fitted before solve_for_target."
            )
        if target_y < self.a0:
            return 0
        rem = target_y - self.a0
        if self.a2 > 1e-18:
            disc = self.a1**2 + 4.0 * self.a2 * rem
            x_est = (-self.a1 + math.sqrt(max(0.0, disc))) / (2.0 * self.a2)
            return int(math.floor(x_est + 1e-9))
        if self.a1 > 1e-12:
            return int(math.floor(rem / self.a1 + 1e-9))
        return None


class GoldTool(ABC):
    """Base class for Goldener tensor computation tools.

    Declares optional resource-profiling hooks consumed by `GoldMemoryEstimator` (and
    future profilers). Tool families that do not yet implement profiling inherit
    `NotImplementedError` defaults.
    """

    @property
    def memory_extrapolator(self) -> GoldExtrapolator:
        """Return a fresh `GoldExtrapolator` matching this tool's memory scaling."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not define a memory extrapolator yet."
        )

    @property
    def default_probe_sizes(self) -> tuple[int, ...]:
        """Return default laptop-safe sample sizes for probing this tool's memory usage."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not define default probe sizes yet."
        )

    def run_memory_probe(self, x: torch.Tensor, **kwargs: Any) -> Any:
        """Execute one synthetic probe tensor through this tool for memory profiling.

        Args:
            x: Synthetic 2D floating tensor shaped `(probe_size, feature_dim)`.
            **kwargs: Tool-specific keyword arguments forwarded from `GoldMemoryEstimator.estimate`.

        Returns:
            Tool output (ignored by the memory estimator).
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support memory probing yet."
        )

    def min_chunk_size(self, **kwargs: Any) -> int:
        """Return the minimum valid chunk size for the given tool keyword arguments.

        Args:
            **kwargs: Tool-specific keyword arguments forwarded from `GoldMemoryEstimator.estimate`.

        Returns:
            Minimum valid chunk size (defaults to `1`).
        """
        return 1


@dataclass(frozen=True)
class MemoryEstimationResult:
    """Result of memory estimation and chunk sizing for a `GoldTool`.

    Attributes:
        available_ram_bytes: Target RAM budget in bytes supplied to `estimate`.
        available_vram_bytes: Target CUDA VRAM budget in bytes supplied to `estimate`,
            or `None` when VRAM budgeting was not requested.
        estimated_full_ram_bytes: Estimated peak RAM delta in bytes for processing all
            `B` vectors at once.
        estimated_full_vram_bytes: Estimated peak CUDA VRAM delta in bytes for processing
            all `B` vectors at once, or `None` when VRAM measurement was inactive.
        recommended_chunk_size: Recommended maximum chunk size (`chunk` argument for
            `GoldDoer` classes) to stay within the target budget(s), or `None` when the
            full input fits without chunking.
        r2_score: Coefficient of determination ($R^2$) of the fitted scaling curve on the
            probe measurements (minimum across RAM and active VRAM fits).
        is_confident: Whether `r2_score >= r2_threshold`.
        probe_sizes: Sample counts actually probed, sorted ascending.
        measured_ram_bytes: Measured peak RAM delta in bytes aligned with `probe_sizes`.
        measured_vram_bytes: Measured peak CUDA VRAM delta in bytes aligned with
            `probe_sizes`, or `None` when VRAM measurement was inactive.
    """

    available_ram_bytes: int
    available_vram_bytes: int | None
    estimated_full_ram_bytes: int
    estimated_full_vram_bytes: int | None
    recommended_chunk_size: int | None
    r2_score: float
    is_confident: bool
    probe_sizes: tuple[int, ...]
    measured_ram_bytes: tuple[int, ...]
    measured_vram_bytes: tuple[int, ...] | None


class GoldMemoryEstimator:
    """Estimate peak RAM/VRAM usage and recommend a safe chunk size for any `GoldTool`.

    A single `GoldMemoryEstimator` instance is reusable across different tools, input
    shapes, and memory budgets. Per-call parameters (`tool`, `input_shape`,
    `available_ram_bytes`, `available_vram_bytes`, `probe_sizes`, and tool-specific
    `**tool_kwargs` such as `n_clusters` for clustering tools) are passed to `estimate`.

    For each probe size `n`, the estimator allocates a synthetic `torch.float32` tensor of
    shape `(n, C)`, invokes `tool.run_memory_probe(x, **tool_kwargs)`, measures peak RSS
    delta (combining 10 ms `psutil` background polling with Unix kernel `ru_maxrss` via
    `get_ru_maxrss_bytes`) and optional CUDA VRAM peak delta, and fits
    `tool.memory_extrapolator` to extrapolate full-size usage and solve for
    `recommended_chunk_size`.

    Memory budgets are supplied explicitly by the caller (no automatic hardware RAM/VRAM
    detection or hidden safety margin), input dtype is assumed to match the caller's data
    (`torch.float32` for synthetic probes), and dimensionality reduction is outside this
    estimator's scope (pass the post-reduction `(B, C)` shape).

    When `isolate_probes=True` (the default), each probe runs in a fresh Python subprocess
    for accurate peak RSS delta measurement, OOM survival, and strict per-probe deadline
    enforcement via `max_probe_time_s`. When `isolate_probes=False` (or if `tool` cannot
    be pickled), probes execute in-process while preserving the tool's `random_state` if
    supported; in-process mode checks `max_probe_time_s` before launching each probe, but
    cannot preempt an already-running C/scikit-learn call.

    Attributes:
        r2_threshold: Minimum $R^2$ required to mark an estimate confident (`is_confident=True`).
        max_probe_time_s: Optional wall-clock guard in seconds across all probes. Enforced
            strictly per probe when `isolate_probes=True`; checked between probes when
            `isolate_probes=False`.
        isolate_probes: Whether to run each probe in an isolated subprocess.
    """

    _POLL_INTERVAL_S: float = 0.01

    def __init__(
        self,
        r2_threshold: float = 0.99,
        max_probe_time_s: float | None = 30.0,
        isolate_probes: bool = True,
    ) -> None:
        """Initialize the GoldMemoryEstimator.

        Args:
            r2_threshold: Confidence gate threshold in `(0.0, 1.0]`. Defaults to `0.99`.
            max_probe_time_s: Optional positive wall-clock time limit in seconds across
                all probes in one `estimate` call. Defaults to `30.0`. When
                `isolate_probes=False`, remaining time is checked before launching each
                probe, but an in-flight C/sklearn call cannot be preempted (use
                `isolate_probes=True` for strict per-probe deadline enforcement).
            isolate_probes: Whether to isolate each probe in a fresh subprocess.
                Defaults to `True`.

        Raises:
            ValueError: If `r2_threshold` is not in `(0.0, 1.0]` or `max_probe_time_s`
                is not positive (when provided).
        """
        validate_scalar(
            r2_threshold,
            "r2_threshold",
            kind="real",
            require_nonnegative=True,
            allow_zero=False,
        )
        if r2_threshold > 1.0:
            raise ValueError(f"r2_threshold must be in (0.0, 1.0], got {r2_threshold}.")
        validate_scalar(
            max_probe_time_s,
            "max_probe_time_s",
            kind="real",
            allow_none=True,
            require_nonnegative=True,
            allow_zero=False,
        )

        self.r2_threshold = float(r2_threshold)
        self.max_probe_time_s = (
            float(max_probe_time_s) if max_probe_time_s is not None else None
        )
        self.isolate_probes = isolate_probes

    @staticmethod
    def _measure_single_probe(
        tool: GoldTool,
        n: int,
        feature_dim: int,
        measure_vram: bool,
        tool_kwargs: dict[str, Any],
    ) -> tuple[int, int | None]:
        """Run one synthetic `torch.float32` probe and measure peak RAM and VRAM deltas.

        Before running `tool.run_memory_probe`, forces garbage collection and snapshots the
        current process RSS (`psutil.Process.memory_info().rss`), the kernel high-water
        mark (`get_ru_maxrss_bytes()`), and—when `measure_vram=True`—resets PyTorch CUDA
        peak memory statistics after synchronizing.

        While allocating the synthetic `(n, feature_dim)` tensor and executing
        `tool.run_memory_probe`, a background daemon thread polls RSS every 10 ms to track
        the peak resident memory even if it stays below an earlier process high-water mark,
        and explicit RSS samples are also taken right after tensor allocation and right
        after the probe returns. The reported RAM delta is the maximum of the polled RSS
        delta and the kernel high-water-mark delta (`final_hwm - baseline_hwm`).

        Args:
            tool: The `GoldTool` instance to probe.
            n: Number of rows (samples) in the synthetic probe tensor.
            feature_dim: Feature dimension `C` of the synthetic probe tensor.
            measure_vram: Whether to also measure PyTorch CUDA peak allocated VRAM delta.
            tool_kwargs: Tool-specific keyword arguments passed to `tool.run_memory_probe`.

        Returns:
            A tuple `(peak_ram_delta_bytes, peak_vram_delta_bytes)` where
            `peak_vram_delta_bytes` is `None` when `measure_vram` is `False`.
        """
        gc.collect()
        proc = psutil.Process(os.getpid())
        baseline_rss = int(proc.memory_info().rss)
        baseline_hwm = get_ru_maxrss_bytes()

        baseline_vram = 0
        if measure_vram:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline_vram = int(torch.cuda.memory_allocated())

        polled_peak_rss = baseline_rss
        stop_event = threading.Event()

        def _poll_rss() -> None:
            """Continuously sample process RSS every 10 ms until stopped."""
            nonlocal polled_peak_rss
            while not stop_event.is_set():
                try:
                    rss = int(proc.memory_info().rss)
                    if rss > polled_peak_rss:
                        polled_peak_rss = rss
                except psutil.Error:
                    break
                stop_event.wait(GoldMemoryEstimator._POLL_INTERVAL_S)

        poller = threading.Thread(target=_poll_rss, daemon=True)
        poller.start()

        try:
            gen = torch.Generator().manual_seed(0)
            x = torch.randn((n, feature_dim), dtype=torch.float32, generator=gen)
            polled_peak_rss = max(polled_peak_rss, int(proc.memory_info().rss))
            tool.run_memory_probe(x, **tool_kwargs)
            polled_peak_rss = max(polled_peak_rss, int(proc.memory_info().rss))
        finally:
            stop_event.set()
            poller.join(timeout=1.0)

        polled_peak_rss = max(polled_peak_rss, int(proc.memory_info().rss))
        polled_delta = max(0, polled_peak_rss - baseline_rss)

        final_hwm = get_ru_maxrss_bytes()
        hwm_delta = max(0, final_hwm - baseline_hwm) if final_hwm > baseline_hwm else 0
        peak_ram_delta = max(polled_delta, hwm_delta)

        peak_vram_delta: int | None = None
        if measure_vram:
            torch.cuda.synchronize()
            peak_vram_delta = max(
                0, int(torch.cuda.max_memory_allocated()) - baseline_vram
            )

        return peak_ram_delta, peak_vram_delta

    @staticmethod
    def _run_subprocess_worker() -> None:
        """Subprocess entry point: read pickled probe spec from stdin and write JSON result."""
        payload = pickle.loads(sys.stdin.buffer.read())
        output_path = Path(payload["output_path"])
        try:
            ram_bytes, vram_bytes = GoldMemoryEstimator._measure_single_probe(
                tool=payload["tool"],
                n=payload["n"],
                feature_dim=payload["feature_dim"],
                measure_vram=payload["measure_vram"],
                tool_kwargs=payload["tool_kwargs"],
            )
            result: dict[str, Any] = {
                "ram_bytes": ram_bytes,
                "vram_bytes": vram_bytes,
                "oom": False,
            }
        except (MemoryError, torch.cuda.OutOfMemoryError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            result = {"ram_bytes": None, "vram_bytes": None, "oom": True}
        output_path.write_text(json.dumps(result), encoding="utf-8")
        logger.debug(f"Completed isolated memory probe for n={payload['n']}: {result}")

    @staticmethod
    def _resolve_probe_sizes(
        tool: GoldTool,
        total_vectors: int,
        probe_sizes: tuple[int, ...] | None,
        min_points: int,
    ) -> tuple[int, ...]:
        """Resolve and validate sorted unique probe sizes for `estimate`.

        Raises:
            ValueError: If explicit `probe_sizes` contain invalid values or values
                exceeding `total_vectors`, or if fewer than `min_points` distinct sizes
                fit within `total_vectors`.
        """
        if probe_sizes is not None:
            if len(probe_sizes) == 0:
                raise ValueError(
                    "probe_sizes must be a non-empty tuple of positive integers."
                )
            for size in probe_sizes:
                validate_scalar(
                    size,
                    "probe_sizes",
                    kind="integer",
                    require_nonnegative=True,
                    allow_zero=False,
                )
            if any(size > total_vectors for size in probe_sizes):
                raise ValueError(
                    f"All probe_sizes must be <= input_shape[0] ({total_vectors})."
                )
            resolved = tuple(sorted(set(int(s) for s in probe_sizes)))
        else:
            resolved = tuple(
                sorted({int(s) for s in tool.default_probe_sizes if s <= total_vectors})
            )

        if len(resolved) < min_points:
            raise ValueError(
                f"At least {min_points} distinct probe sizes <= {total_vectors} are "
                f"required to fit {tool.memory_extrapolator.__class__.__name__}, "
                f"got {resolved}."
            )
        return resolved

    @staticmethod
    def _fits_budget(
        ram_bytes: int,
        vram_bytes: int | None,
        available_ram_bytes: int,
        available_vram_bytes: int | None,
    ) -> bool:
        """Return whether measured or predicted memory fits within all active budgets."""
        if ram_bytes > available_ram_bytes:
            return False
        if (
            available_vram_bytes is not None
            and vram_bytes is not None
            and vram_bytes > available_vram_bytes
        ):
            return False
        return True

    def _remaining_time_s(self, start_time: float) -> float | None:
        """Return remaining wall-clock probe time in seconds, or `None` if unbounded."""
        if self.max_probe_time_s is None:
            return None
        return max(0.0, self.max_probe_time_s - (time.perf_counter() - start_time))

    def _probe_in_process(
        self,
        tool: GoldTool,
        n: int,
        feature_dim: int,
        measure_vram: bool,
        tool_kwargs: dict[str, Any],
    ) -> tuple[int | None, int | None, bool, bool]:
        """Run one probe in-process while preserving `tool` random state if supported."""
        saved_state = getattr(tool, "random_state", None)
        update_random_state = getattr(tool, "update_random_state", None)
        state_snapshot = copy.deepcopy(saved_state) if saved_state is not None else None
        try:
            ram_bytes, vram_bytes = self._measure_single_probe(
                tool=tool,
                n=n,
                feature_dim=feature_dim,
                measure_vram=measure_vram,
                tool_kwargs=tool_kwargs,
            )
            return ram_bytes, vram_bytes, False, False
        except (MemoryError, torch.cuda.OutOfMemoryError):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return None, None, True, False
        finally:
            if state_snapshot is not None and callable(update_random_state):
                update_random_state(state_snapshot)

    def _probe_subprocess(
        self,
        tool: GoldTool,
        n: int,
        feature_dim: int,
        measure_vram: bool,
        tool_kwargs: dict[str, Any],
        timeout_s: float | None,
    ) -> tuple[int | None, int | None, bool, bool]:
        """Run one probe in an isolated Python subprocess and read its JSON output."""
        env = os.environ.copy()
        package_root = str(Path(__file__).resolve().parent.parent)
        existing_pythonpath = env.get("PYTHONPATH", "")
        if package_root not in existing_pythonpath.split(os.pathsep):
            env["PYTHONPATH"] = (
                f"{package_root}{os.pathsep}{existing_pythonpath}"
                if existing_pythonpath
                else package_root
            )
        cmd = [
            sys.executable,
            "-c",
            "from goldener.profile import GoldMemoryEstimator; "
            "GoldMemoryEstimator._run_subprocess_worker()",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "probe_result.json"
            payload = pickle.dumps(
                {
                    "tool": tool,
                    "n": n,
                    "feature_dim": feature_dim,
                    "measure_vram": measure_vram,
                    "tool_kwargs": tool_kwargs,
                    "output_path": str(output_path),
                }
            )
            try:
                completed = subprocess.run(
                    cmd,
                    input=payload,
                    capture_output=True,
                    timeout=timeout_s,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                logger.warning(
                    f"Memory probe at n={n} timed out after {timeout_s:.2f}s."
                    if timeout_s is not None
                    else f"Memory probe at n={n} timed out."
                )
                return None, None, False, True

            if completed.returncode != 0:
                stderr_text = completed.stderr.decode("utf-8", errors="replace").strip()
                logger.warning(
                    f"Isolated memory probe at n={n} exited with code {completed.returncode}"
                    + (f": {stderr_text[-300:]}" if stderr_text else ".")
                )
                return None, None, True, False

            if not output_path.exists():
                raise RuntimeError(
                    f"Isolated memory probe at n={n} produced no result file."
                )

            parsed = json.loads(output_path.read_text(encoding="utf-8"))
            return (
                parsed["ram_bytes"],
                parsed["vram_bytes"],
                bool(parsed["oom"]),
                False,
            )

    def _run_probe(
        self,
        tool: GoldTool,
        n: int,
        feature_dim: int,
        measure_vram: bool,
        tool_kwargs: dict[str, Any],
        start_time: float,
        use_subprocess: bool,
    ) -> tuple[int | None, int | None, bool, bool]:
        """Dispatch a single probe while respecting `max_probe_time_s`."""
        remaining = self._remaining_time_s(start_time)
        if remaining is not None and remaining <= 0.0:
            return None, None, False, True
        if use_subprocess:
            return self._probe_subprocess(
                tool=tool,
                n=n,
                feature_dim=feature_dim,
                measure_vram=measure_vram,
                tool_kwargs=tool_kwargs,
                timeout_s=remaining,
            )
        return self._probe_in_process(
            tool=tool,
            n=n,
            feature_dim=feature_dim,
            measure_vram=measure_vram,
            tool_kwargs=tool_kwargs,
        )

    @staticmethod
    def _compute_chunk_size(
        max_safe_size: int | None,
        total_vectors: int,
        min_chunk: int,
    ) -> int | None:
        """Convert a maximum safe chunk size into `recommended_chunk_size` or `None`.

        Raises:
            RuntimeError: If `max_safe_size` is smaller than `min_chunk`.
        """
        if max_safe_size is None or max_safe_size >= total_vectors:
            return None
        if max_safe_size < min_chunk:
            raise RuntimeError(
                f"No chunk size at least {min_chunk} fits the provided memory budget."
            )
        return int(max_safe_size)

    def estimate(
        self,
        tool: GoldTool,
        input_shape: tuple[int, int],
        available_ram_bytes: int,
        available_vram_bytes: int | None = None,
        probe_sizes: tuple[int, ...] | None = None,
        **tool_kwargs: Any,
    ) -> MemoryEstimationResult:
        """Probe `tool`, fit its memory extrapolator, and recommend a safe chunk size.

        Args:
            tool: The `GoldTool` instance to profile (must implement `memory_extrapolator`,
                `default_probe_sizes`, and `run_memory_probe`).
            input_shape: Two-element `(B, C)` tuple with total vector count `B > 0`
                and feature dimension `C > 0`.
            available_ram_bytes: Explicit positive RAM budget in bytes.
            available_vram_bytes: Optional explicit positive CUDA VRAM budget in bytes.
            probe_sizes: Optional tuple of positive integer probe sizes `<= B`. When `None`,
                uses `tool.default_probe_sizes` filtered to `<= B`.
            **tool_kwargs: Tool-specific keyword arguments forwarded to
                `tool.run_memory_probe` and `tool.min_chunk_size` (for example,
                `n_clusters=10` for clustering tools).

        Returns:
            A `MemoryEstimationResult` containing target budgets, extrapolated full-input
            usage, `recommended_chunk_size` (`None` when the full input fits), $R^2$
            confidence diagnostics, and probe measurements.

        Raises:
            ValueError: If `input_shape`, budgets, `probe_sizes`, or tool arguments are
                invalid, or if fewer distinct probe sizes than `extrapolator.min_points`
                are available.
            NotImplementedError: If `tool` does not implement memory profiling hooks.
            RuntimeError: If too few probes complete within memory/time limits to fit the
                extrapolator, or if no chunk size at least `tool.min_chunk_size` fits the
                provided memory budget(s).
        """
        if len(input_shape) != 2:
            raise ValueError(
                f"input_shape must be a (B, C) tuple of positive integers, got {input_shape}."
            )
        validate_scalar(
            input_shape[0],
            "input_shape[0]",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            input_shape[1],
            "input_shape[1]",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            available_ram_bytes,
            "available_ram_bytes",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            available_vram_bytes,
            "available_vram_bytes",
            kind="integer",
            allow_none=True,
            require_nonnegative=True,
            allow_zero=False,
        )

        total_vectors = int(input_shape[0])
        feature_dim = int(input_shape[1])
        ram_budget = int(available_ram_bytes)
        vram_budget = (
            int(available_vram_bytes) if available_vram_bytes is not None else None
        )

        ram_extrapolator = tool.memory_extrapolator
        min_points = ram_extrapolator.min_points
        min_chunk = tool.min_chunk_size(**tool_kwargs)
        resolved_sizes = self._resolve_probe_sizes(
            tool=tool,
            total_vectors=total_vectors,
            probe_sizes=probe_sizes,
            min_points=min_points,
        )
        measure_vram = vram_budget is not None and check_cuda_available(
            warn_if_unavailable=True
        )
        start_time = time.perf_counter()

        use_subprocess = self.isolate_probes
        if use_subprocess:
            try:
                pickle.dumps((tool, tool_kwargs))
            except (pickle.PicklingError, AttributeError, TypeError):
                logger.warning(
                    "Tool cannot be pickled for subprocess isolation; "
                    "falling back to in-process probing."
                )
                use_subprocess = False

        measured_by_size: dict[int, tuple[int, int | None]] = {}
        upper_unsafe_n: int | None = None

        for idx, probe_n in enumerate(resolved_sizes):
            if idx > 0:
                remaining = self._remaining_time_s(start_time)
                if remaining is not None and remaining <= 0.0:
                    logger.warning(
                        f"Stopping memory probes after {idx} runs due to "
                        f"max_probe_time_s={self.max_probe_time_s}s."
                    )
                    break

            ram_b, vram_b, oom, timed_out = self._run_probe(
                tool=tool,
                n=probe_n,
                feature_dim=feature_dim,
                measure_vram=measure_vram,
                tool_kwargs=tool_kwargs,
                start_time=start_time,
                use_subprocess=use_subprocess,
            )
            if timed_out:
                break
            if oom or ram_b is None:
                upper_unsafe_n = probe_n
                break

            measured_by_size[probe_n] = (ram_b, vram_b)
            if not self._fits_budget(ram_b, vram_b, ram_budget, vram_budget):
                upper_unsafe_n = probe_n
                break

        if len(measured_by_size) < min_points:
            if upper_unsafe_n is not None and upper_unsafe_n <= min_chunk:
                raise RuntimeError(
                    f"No chunk size at least {min_chunk} fits the provided memory budget."
                )
            raise RuntimeError(
                f"Memory estimation failed: only {len(measured_by_size)} probe(s) "
                f"completed within the provided memory and time limits, but "
                f"{ram_extrapolator.__class__.__name__} requires at least {min_points}."
            )

        sorted_sizes = tuple(sorted(measured_by_size))
        ram_vals = tuple(measured_by_size[n][0] for n in sorted_sizes)
        vram_vals: tuple[int, ...] | None = None
        if measure_vram:
            vram_list: list[int] = []
            for n in sorted_sizes:
                vram = measured_by_size[n][1]
                vram_list.append(0 if vram is None else vram)
            vram_vals = tuple(vram_list)

        ram_r2 = ram_extrapolator.fit(sorted_sizes, ram_vals)
        est_full_ram = (
            measured_by_size[total_vectors][0]
            if total_vectors in measured_by_size
            else max(0, int(round(ram_extrapolator.predict(total_vectors))))
        )

        vram_extrapolator: GoldExtrapolator | None = None
        est_full_vram: int | None = None
        r2_score = ram_r2

        if vram_vals is not None:
            vram_extrapolator = tool.memory_extrapolator
            vram_r2 = vram_extrapolator.fit(sorted_sizes, vram_vals)
            est_full_vram = (
                measured_by_size[total_vectors][1]
                if total_vectors in measured_by_size
                else max(0, int(round(vram_extrapolator.predict(total_vectors))))
            )
            r2_score = min(ram_r2, vram_r2)

        is_confident = r2_score >= self.r2_threshold
        if not is_confident:
            logger.warning(
                f"Memory scaling fit R^2={r2_score:.4f} is below "
                f"r2_threshold={self.r2_threshold:.4f}; extrapolated chunk size may be "
                "inaccurate."
            )

        if upper_unsafe_n is None and self._fits_budget(
            est_full_ram, est_full_vram, ram_budget, vram_budget
        ):
            rec_chunk: int | None = None
        else:
            ram_limit_n = ram_extrapolator.solve_for_target(ram_budget)
            vram_limit_n = (
                vram_extrapolator.solve_for_target(vram_budget)
                if vram_extrapolator is not None and vram_budget is not None
                else None
            )
            bounds = [
                n for n in (total_vectors, ram_limit_n, vram_limit_n) if n is not None
            ]
            if upper_unsafe_n is not None:
                bounds.append(upper_unsafe_n - 1)
            rec_chunk = self._compute_chunk_size(
                max_safe_size=min(bounds),
                total_vectors=total_vectors,
                min_chunk=min_chunk,
            )

        return MemoryEstimationResult(
            available_ram_bytes=ram_budget,
            available_vram_bytes=vram_budget,
            estimated_full_ram_bytes=est_full_ram,
            estimated_full_vram_bytes=est_full_vram,
            recommended_chunk_size=rec_chunk,
            r2_score=r2_score,
            is_confident=is_confident,
            probe_sizes=sorted_sizes,
            measured_ram_bytes=ram_vals,
            measured_vram_bytes=vram_vals,
        )
