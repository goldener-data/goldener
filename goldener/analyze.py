"""Analyze prediction severity for vectorized samples within semantic clusters.

Use this stage after vectorization and, when grouping by cluster, after
`goldener.clusterize.GoldClusterizer`. Tensor tools compute per-vector severity
and group summaries. Dataset and table orchestration persist the results.

- `GoldPredictionAnalysisTool` defines the tensor interface for analyzing a group
  of vectors and their predictions.
- `GoldHardPredictionAnalysisTool` computes severity from losses or class
  probabilities and summarizes the scores for the group.
- `GoldPredictionAnalyzer` persists analysis per vector and retrieves group
  summaries with member scores by vector or sample ID.
- `PredictionAnalysis` describe tool and retrieval results.
"""

from __future__ import annotations

import logging
import math
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Literal

import pixeltable as pxt
import torch
from pixeltable import Error
from pixeltable._query import Query
from pixeltable.catalog import Table
from pixeltable.type_system import ArrayType
from torch.utils.data import DataLoader, Dataset

from tqdm import tqdm

from goldener.clusterize import get_random_chunk_assignment
from goldener.torch_utils import get_dataset_sample_dict
from goldener.utils import filter_batch_from_indices
from goldener.do import GoldDoerWithTable
from goldener.profile import GoldTool
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    check_pxt_table_has_primary_key,
    get_expr_from_column_name,
    get_valid_table,
    make_batch_ready_for_table,
    validate_vector_column,
)
from goldener.utils import validate_batched_tensor, validate_scalar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionAnalysis:
    """Scalar statistics and per-vector tensor scores for prediction analysis over vectors.

    Attributes:
        score: The mean severity over all vectors.
        vector_scores: One severity per input vector, with larger values worse.
        n_vectors: The number of vectors analyzed.
        variance: The population variance of vector severity.
        min_score: The lowest vector severity.
        max_score: The highest vector severity.
        mode: Name of the scoring mode used by the tool.
        min_target_probability: Optional per-vector minimum target probability.
            Missing target classes are represented by NaN.
        max_non_target_probability: Optional per-vector maximum non-target probability.
            Missing non-target classes are represented by NaN.
    """

    score: float
    vector_scores: torch.Tensor
    n_vectors: int
    variance: float
    min_score: float
    max_score: float
    mode: str
    min_target_probability: torch.Tensor | None = None
    max_non_target_probability: torch.Tensor | None = None

    @classmethod
    def from_scores(
        cls,
        scores: torch.Tensor,
        mode: str,
        min_target_probability: torch.Tensor | None = None,
        max_non_target_probability: torch.Tensor | None = None,
    ) -> PredictionAnalysis:
        """Create a VectorsPredictionAnalysis from per-vector severity scores.

        Args:
            scores: One severity score per vector.
            mode: Name of the scoring mode used by the tool.
            min_target_probability: Optional per-vector minimum target probability.
                Missing target classes are represented by NaN.
            max_non_target_probability: Optional per-vector maximum non-target probability.
                Missing non-target classes are represented by NaN.
        """
        return cls(
            score=float(scores.mean().item()),
            vector_scores=scores,
            n_vectors=len(scores),
            variance=float(scores.var(unbiased=False).item()),
            min_score=float(scores.min().item()),
            max_score=float(scores.max().item()),
            mode=mode,
            min_target_probability=min_target_probability,
            max_non_target_probability=max_non_target_probability,
        )

    @classmethod
    def from_analyses(
        cls,
        analyses: list[PredictionAnalysis],
    ) -> PredictionAnalysis:
        """Combine prediction analyses in the same PredictionAnalysis.

        Args:
            analyses: Nonempty list of PredictionAnalysis with the same scoring mode.

        Returns:
            Analysis with statistics recomputed across all vectors.

        Raises:
            ValueError: If the list is empty, modes differ, or a probability
                summary is present in only some chunks.
        """
        if not analyses:
            raise ValueError("analyses must not be empty.")

        mode = analyses[0].mode
        if any(chunk.mode != mode for chunk in analyses):
            raise ValueError("All analyses must have the same mode.")

        vector_scores = torch.cat([chunk.vector_scores for chunk in analyses])
        min_target_probabilities = [
            chunk.min_target_probability
            for chunk in analyses
            if chunk.min_target_probability is not None
        ]
        if 0 < len(min_target_probabilities) < len(analyses):
            raise ValueError(
                "All analyses must consistently provide min_target_probability."
            )

        max_non_target_probabilities = [
            chunk.max_non_target_probability
            for chunk in analyses
            if chunk.max_non_target_probability is not None
        ]
        if 0 < len(max_non_target_probabilities) < len(analyses):
            raise ValueError(
                "All analyses must consistently provide max_non_target_probability."
            )

        return cls.from_scores(
            vector_scores,
            mode=mode,
            min_target_probability=torch.cat(min_target_probabilities)
            if len(min_target_probabilities) > 0
            else None,
            max_non_target_probability=torch.cat(max_non_target_probabilities)
            if len(max_non_target_probabilities) > 0
            else None,
        )

    @staticmethod
    def _probabilities_to_list(
        probabilities: torch.Tensor | None,
    ) -> list[float | None] | None:
        """Convert probabilities to a JSON-safe list, replacing missing values by None.

        Missing target and non-target classes are stored as NaN in the tensors, which is
        not valid JSON and cannot be written to a Pixeltable Json column.
        """
        if probabilities is None:
            return None
        return [
            None if math.isnan(probability) else probability
            for probability in probabilities.tolist()
        ]

    @staticmethod
    def _list_to_probabilities(
        probabilities: list[float | None] | None,
    ) -> torch.Tensor | None:
        """Convert a list of probabilities back to a tensor, restoring missing values as NaN."""
        if probabilities is None:
            return None
        return torch.tensor(
            [
                float("nan") if probability is None else probability
                for probability in probabilities
            ]
        )

    def to_dict(self) -> dict:
        """Serialize the analysis as a dictionary."""
        return {
            "score": self.score,
            "n_vectors": self.n_vectors,
            "vector_scores": self.vector_scores.tolist(),
            "variance": self.variance,
            "min_score": self.min_score,
            "max_score": self.max_score,
            "mode": self.mode,
            "min_target_probability": self._probabilities_to_list(
                self.min_target_probability
            ),
            "max_non_target_probability": self._probabilities_to_list(
                self.max_non_target_probability
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> PredictionAnalysis:
        """Deserialize the analysis from a dictionary."""
        return cls(
            score=data["score"],
            vector_scores=torch.tensor(data["vector_scores"]),
            n_vectors=data["n_vectors"],
            variance=data["variance"],
            min_score=data["min_score"],
            max_score=data["max_score"],
            mode=data["mode"],
            min_target_probability=cls._list_to_probabilities(
                data.get("min_target_probability")
            ),
            max_non_target_probability=cls._list_to_probabilities(
                data.get("max_non_target_probability")
            ),
        )


class GoldPredictionAnalysisTool(GoldTool):
    """Compute per-vector severity and one summary for a vector group.

    Attributes:
        mode: Whether predictions are scalar losses or class probabilities.
        include_non_target: Whether non-target probabilities contribute to severity.
            Defaults to True. Ignored in loss mode and when targets are omitted.
    """

    def __init__(
        self,
        mode: Literal["loss", "probability"] = "loss",
        include_non_target: bool = True,
    ) -> None:
        """Select the prediction interpretation used to calculate severity.

        Args:
            mode: `"loss"` expects one scalar per vector. `"probability"` expects
                class probabilities and accepts binary or multi-hot targets.
            include_non_target: Include the maximum non-target probability in
                target-based severity. Defaults to True. If False, use only one
                minus the minimum target probability, or zero for all-zero target
                rows. Ignored in loss mode and when targets are omitted.

        Raises:
            ValueError: If `mode` is unsupported or `include_non_target` is not
                a boolean.
        """
        if mode not in ("loss", "probability"):
            raise ValueError("mode must be 'loss' or 'probability'.")
        self.mode = mode
        if not isinstance(include_non_target, bool):
            raise ValueError("include_non_target must be a boolean.")
        self.include_non_target = include_non_target

    @abstractmethod
    def analyse(
        self,
        x: torch.Tensor,
        preds: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> PredictionAnalysis:
        """Analyze predictions for one group of vectors.

        Args:
            x: Floating tensor shaped `(num_vectors, feature_dim)`.
            preds: Predictions with one row per input vector.
            target: Optional targets with one row per input vector.

        Returns: A Prediction analysis of the group.
        """


class GoldHardPredictionAnalysisTool(GoldPredictionAnalysisTool):
    """Compute deterministic loss or probability-based prediction severity.

    Loss values are already severity scores.

    Probability mode uses one minus the minimum target probability plus the
    maximum non-target probability, divided by two. Set `include_non_target` to
    False to score only target confidence, using one minus the minimum
    target probability.

    With no target provided, it uses one minus the maximum probability.

    All-zero target rows use `max(p)` when non-targets are included, otherwise
    zero. When targets are omitted entirely, severity instead measures uncertainty
    using `1 - max(p)`.

    Attributes:
        mode: Whether predictions are scalar losses or class probabilities.
        include_non_target: Whether non-target probabilities contribute to severity.
            Defaults to True. Ignored in loss mode and when targets are omitted.
    """

    def analyse(
        self,
        x: torch.Tensor,
        preds: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> PredictionAnalysis:
        """Return one severity score per vector and statistics for the group.

        Args:
            x: Finite floating tensor shaped `(num_vectors, feature_dim)`.
            preds: Finite scalar losses shaped `(num_vectors,)` or class probabilities
                shaped `(num_vectors, num_classes)` with values at most one.
            target: Optional binary values with the same shape as predictions.
                One-dimensional predictions and targets represent one class.
                With `include_non_target=True`, all-zero rows use the maximum
                predicted probability as severity; otherwise they score zero.
                Omitting targets uses one minus the maximum prediction regardless
                of `include_non_target`. Ignored in loss mode.

        Returns:
            A Prediction analysis of the group.

        Raises:
            ValueError: If tensor shapes, values, probabilities, or targets are invalid.
        """
        validate_batched_tensor(x, dim=2, batch_size=None, name="x", kind="floating")
        validate_batched_tensor(
            preds,
            dim=1 if preds.ndim == 1 else 2,
            batch_size=len(x),
            name="preds",
            kind="floating",
        )

        if self.mode == "loss":
            if preds.ndim != 1:
                raise ValueError("preds must be a 1D tensor of scalar losses.")
            scores, min_target, max_non_target = preds, None, None
        else:
            scores, min_target, max_non_target = self._severity_from_probability(
                preds, target
            )
        return PredictionAnalysis.from_scores(
            scores, self.mode, min_target, max_non_target
        )

    def _severity_from_probability(
        self, preds: torch.Tensor, target: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Compute probability severity and class extrema for each input vector.

        Each row represents one vector and each column one class. Target entries
        equal to one identify target classes; zeros identify non-target classes.
        Let ``p_target`` be the minimum probability among target classes and
        ``p_non_target`` the maximum among non-target classes. Scores are computed
        independently for each row. When ``include_non_target=True``:

        - With both kinds of class: ``(1 - p_target + p_non_target) / 2``.
        - With only target classes: ``1 - p_target``.
        - With only non-target classes (an all-zero target row): ``max(preds)``.
        - With ``target=None``: ``1 - max(preds)`` for every row.

        When ``include_non_target=False``, rows with any target classes use
        ``1 - p_target`` and all-zero target rows score zero. Omitting targets
        still uses ``1 - max(preds)`` regardless of this option. Class extrema
        are returned even when non-target probabilities are excluded from scores.

        Probabilities need not sum to one. Scores lie in ``[0, 1]`` for valid inputs.

        Args:
            preds: Finite floating probabilities in ``[0, 1]``, shaped
                ``(num_vectors, num_classes)`` or ``(num_vectors,)`` for one
                class. Both dimensions must be nonempty. The caller validates
                rank, floating dtype, and finiteness; this helper checks bounds.
            target: Optional integer binary or multi-hot tensor on the same
                device as ``preds``, with matching shape after one-dimensional
                inputs are interpreted as single-column tensors. Boolean and
                floating targets are not accepted. ``None`` selects uncertainty
                scoring instead of target-based severity.

        Returns:
            A tuple ``(scores, min_target, max_non_target)`` in input row order.
            Each tensor has shape ``(num_vectors,)`` and retains the prediction
            dtype and device. ``min_target`` contains NaN for rows without target
            classes; ``max_non_target`` contains NaN for rows without non-target
            classes. Both summaries are ``None`` when ``target`` is ``None``.
            Input tensors are not modified.

        Raises:
            ValueError: If a probability is outside ``[0, 1]``, or targets have
                an invalid rank, dtype, empty dimension, mismatched shape, or
                values other than zero and one.
        """
        assert self.mode == "probability"
        if preds.ndim == 1:
            preds = preds.unsqueeze(1)
        if ((preds < 0) | (preds > 1)).any():
            raise ValueError("Probabilities must be between 0 and 1.")

        if target is None:
            return 1 - preds.max(dim=1).values, None, None

        validate_batched_tensor(
            target,
            dim=1 if target.ndim == 1 else 2,
            batch_size=len(preds),
            name="target",
            kind="integer",
            require_nonnegative=True,
        )

        if target.ndim == 1:
            target = target.unsqueeze(1)

        if target.shape != preds.shape:
            raise ValueError("target must match preds shape.")

        if ((target != 0) & (target != 1)).any():
            raise ValueError("multi-hot targets must contain only zeros and ones.")

        active = target == 1
        has_target = active.any(dim=1)
        has_non_target = (~active).any(dim=1)

        min_target = preds.masked_fill(~active, torch.inf).min(dim=1).values
        max_non_target = preds.masked_fill(active, -torch.inf).max(dim=1).values

        if not self.include_non_target:
            scores = torch.where(
                has_target, 1 - min_target, torch.zeros_like(min_target)
            )
        else:
            scores = torch.where(
                has_target & has_non_target,
                (1 - min_target + max_non_target) / 2,
                torch.where(has_target, 1 - min_target, max_non_target),
            )

        return (
            scores,
            min_target.masked_fill(~has_target, torch.nan),
            max_non_target.masked_fill(~has_non_target, torch.nan),
        )


class GoldPredictionAnalyzer(GoldDoerWithTable):
    """Make prediction analysis for groups of vectorized samples.

    The GoldPredictionAnalyzer processes a dataset or PixelTable table using a
    shared prediction analysis tool. Results are stored in a local PixelTable table specified
    by `table_path`. Repeated calls reuse completed groups. Each label is analyzed independently,
    with one tool call per chunk and cluster within that label.

    The analysis runs sequentially in a single process. Distributed processing is
    not implemented. The table is created or validated automatically and links
    each result to its sample (`idx`) and vector (`idx_vector`). Dataset tensors
    are stored as NumPy arrays.

    Attributes:
        table_path: Path to the PixelTable table where analysis results will be stored locally.
        analyzer: Tool to analyze prediction.
        analysis_key: Column name for analysis results. Defaults to "analysis".
        vectorized_key: Key containing vectorized data for analysis. Defaults to "vectorized".
        prediction_key: Key containing losses or class probabilities. Defaults to "performance".
        target_key: Optional column containing class targets. Defaults to None.
        cluster_key: Optional column containing integer cluster IDs. Defaults to "cluster".
        label_key: Optional column used to group vectors by label. Defaults to None.
        include_vectorized_in_table: Whether to copy vectors, predictions, and targets from Table inputs.
            Defaults to False. Dataset inputs always retain vectors.
        chunk: Positive integer maximum number of source Table rows analyzed together. Defaults to None, which uses `batch_size`.
        distribute: Whether to use distributed processing. Only False is supported. Defaults to False.
        collate_fn: Optional collate function for the DataLoader. If None,
            `collate_keeping_sequences_as_sequences` is used.
        to_keep_schema: Optional dictionary defining additional columns to keep from
            the source dataset/table. Values are PixelTable types.
        min_pxt_insert_size: Minimum number of source rows to accumulate before inserting into PixelTable.
            Defaults to 100.
        batch_size: Batch size used for dataset ingestion. Defaults to 1.
        num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
        allow_existing: Whether to allow using an existing table. Defaults to True.
        drop_table: Whether to drop the analysis table after creating the dataset when
            using `analyze_in_dataset`. Defaults to False.
        max_batches: Positive limit on input batches examined during staging.
            Defaults to None for all batches. All staged groups are analyzed.
        random_state: Optional integer seed for reproducible chunk assignment. Defaults to None.
    """

    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }

    def __init__(
        self,
        table_path: str,
        analyzer: GoldPredictionAnalysisTool,
        analysis_key: str = "analysis",
        vectorized_key: str = "vectorized",
        prediction_key: str = "performance",
        target_key: str | None = None,
        label_key: str | None = None,
        cluster_key: str | None = "cluster",
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        chunk: int | None = None,
        collate_fn: Callable | None = None,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        max_batches: int | None = None,
        drop_table: bool = False,
        include_vectorized_in_table: bool = False,
        random_state: int | None = None,
    ) -> None:
        """Initialize the GoldPredictionAnalyzer.

        Args:
            table_path: Path to the PixelTable table where analysis results will be stored locally.
            analyzer: Tool to analyze prediction.
            analysis_key: Column name for analysis results. Defaults to "analysis".
            vectorized_key: Key containing vectorized data for analysis. Defaults to "vectorized".
            prediction_key: Key containing losses or class probabilities. Defaults to "performance".
            target_key: Optional column containing class targets. Defaults to None.
            cluster_key: Optional column containing integer cluster IDs. Defaults to "cluster".
            label_key: Optional column used to group vectors by label. Defaults to None.
            include_vectorized_in_table: Whether to copy vectors, predictions, and targets from Table inputs.
                Defaults to False. Dataset inputs always retain vectors.
            chunk: Positive integer maximum number of source Table rows compute together. Defaults to None, which uses `batch_size`.
            distribute: Whether to use distributed processing. Only False is supported. Defaults to False.
            collate_fn: Optional collate function for the DataLoader. If None,
                `collate_keeping_sequences_as_sequences` is used.
            to_keep_schema: Optional dictionary defining additional columns to keep from
                the source dataset/table. Values are PixelTable types.
            min_pxt_insert_size: Minimum number of source rows to accumulate before inserting into PixelTable.
                Defaults to 100.
            batch_size: Batch size used for dataset ingestion. Defaults to 1.
            num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
            allow_existing: Whether to allow using an existing table. Defaults to True.
            drop_table: Whether to drop the analysis table after creating the dataset when
                using `analyze_in_dataset`. Defaults to False.
            max_batches: Positive limit on input batches examined during staging.
                Defaults to None for all batches. All staged groups are analyzed.
            random_state: Optional integer seed for reproducible chunk assignment. Defaults to None.

        Raises:
            ValueError: If grouping or batching options are invalid, two column keys
                share a name, a column key uses an identity name, or `to_keep_schema`
                redefines an identity or analysis column.
            NotImplementedError: If `distribute` is True.
        """
        validate_scalar(
            max_batches,
            "max_batches",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )
        validate_scalar(
            batch_size,
            "batch_size",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            num_workers,
            "num_workers",
            kind="integer",
            require_nonnegative=True,
            allow_zero=True,
        )
        validate_scalar(
            chunk,
            "chunk",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )
        validate_scalar(
            min_pxt_insert_size,
            "min_pxt_insert_size",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            random_state,
            "random_state",
            kind="integer",
            require_nonnegative=True,
            allow_zero=True,
            allow_none=True,
        )
        self.include_vectorized_in_table = include_vectorized_in_table
        self.cluster_key = cluster_key
        self.vectorized_key = vectorized_key
        self.prediction_key = prediction_key
        self.analysis_key = analysis_key
        self.target_key = target_key
        self.chunk = chunk
        self.analyzer = analyzer
        self.random_state = random_state

        self.distribute = distribute

        super().__init__(
            table_path=table_path,
            allow_existing=allow_existing,
            drop_table=drop_table,
            max_batches=max_batches,
            collate_fn=collate_fn,
            to_keep_schema=to_keep_schema,
            min_pxt_insert_size=min_pxt_insert_size,
            batch_size=batch_size,
            num_workers=num_workers,
            label_key=label_key,
        )

    @property
    def distribute(self) -> bool:
        """Whether distributed processing is enabled."""
        return self._distribute

    @distribute.setter
    def distribute(self, value: bool) -> None:
        """Set whether distributed processing is enabled.

        Raises:
            NotImplementedError: If `value` is True.
        """
        if value:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldPredictionAnalyzer."
            )
        self._distribute = False

    def analyze_in_table(self, to_analyse: Dataset | Table) -> Table:
        """Analyze predictions and store results in a Pixeltable table.

        The analysis tool processes each group of already vectorized representations
        and stores results in the table specified by `table_path`.

        This method is idempotent: Repeated calls reuse completed groups. Inputs,
        tool state, and analysis settings must remain unchanged when resuming.
        `max_batches` limits input batches examined during staging.
        Increase or remove the limit to stage more rows. Groups that gain
        members are analyzed again so their statistics cover all staged vectors.

        Args:
            to_analyse: Dataset or Table to analyze. Dataset items must contain a 1D
                floating vector under `vectorized_key` and its prediction under
                `prediction_key`. Collation must produce vectors shaped
                `(batch_size, feature_dim)` and predictions with one row per vector.
                Missing `idx_vector` values default to row positions, and missing
                `idx` values default to vector IDs. Both inputs require configured
                cluster, label, scope, target, and retained columns when specified.

        Returns:
            A Pixeltable Table containing results in `analysis_key`, sample
            indices in `idx`, vector indices in `idx_vector`, and staged columns.
            Table vectors are omitted unless `include_vectorized_in_table` is True.
            Unprocessed vectors have null analysis values.

        Raises:
            ValueError: If inputs, the destination table, or analysis results are invalid.
        """
        analysis_table = self.setup_analysis_table(to_analyse)

        to_analyse = to_analyse if isinstance(to_analyse, Table) else analysis_table

        if self.distribute:
            self._distributed_analyze(
                analysis_table=analysis_table, to_analyse=to_analyse
            )
        else:
            self._sequential_analyze(
                analysis_table=analysis_table, to_analyse=to_analyse
            )

        return analysis_table

    def analyze_in_dataset(self, to_analyse: Dataset | Table) -> GoldPxtTorchDataset:
        """Analyze predictions and return a GoldPxtTorchDataset.

        The analysis tool processes each group of already vectorized representations
        and stores results in the table specified by `table_path`.

        This method calls `analyze_in_table` to populate or resume the analysis
        table, then wraps the results in a `GoldPxtTorchDataset`. If `drop_table`
        is True, the method removes the table after creating the dataset. The
        cached dataset remains usable after deletion. When the analysis table is
        retained, use `get_cluster_analysis(..., idx_key="idx")` to aggregate
        member scores by sample within each group.

        Args:
            to_analyse: Dataset or Table with one vector and prediction per row.
                The inputs and ID requirements are the same as for `analyze_in_table`.

        Returns:
            A `GoldPxtTorchDataset` containing results under `analysis_key`,
            sample IDs under `idx`, vector IDs under `idx_vector`, and staged columns.
            Table vectors are omitted unless `include_vectorized_in_table` is True.

        Raises:
            ValueError: If validation in `analyze_in_table` fails.
        """
        analysis_table = self.analyze_in_table(to_analyse)

        dataset = GoldPxtTorchDataset(analysis_table, keep_cache=True)

        if self.drop_table:
            pxt.drop_table(self.table_path)

        return dataset

    def setup_analysis_table(self, to_analyse: Dataset | Table) -> Table:
        """Set up the analysis table based on the source dataset or table.

        Args:
            to_analyse: Dataset or Table containing already vectorized samples and
                predictions. Dataset indices default to row positions for missing
                vector IDs and to vector IDs for missing sample IDs.

        Returns:
            A PixelTable Table populated with source indices and staged columns.
            Table vectors are omitted unless `include_vectorized_in_table` is True.
            Existing results are preserved and new rows have null analysis values.
            This method stages rows without running the analysis tool.

        Raises:
            ValueError: If `allow_existing` is False and the table already exists,
                or the source or existing table is incompatible with the analysis.
        """
        logger.info(f"Loading the existing analysis table from {self.table_path}")
        try:
            old_analysis_table = pxt.get_table(self.table_path, if_not_exists="ignore")
        except Error:
            logger.info(f"No existing analysis table from {self.table_path}")
            old_analysis_table = None

        if old_analysis_table is not None:
            if not self.allow_existing:
                raise ValueError(
                    f"Table at path {self.table_path} already exists and allow_existing is set to False."
                )
            check_pxt_table_has_primary_key(old_analysis_table, {"idx_vector"})

        if isinstance(to_analyse, Table):
            analysis_table = self._analysis_table_from_table(
                analyze_from=to_analyse, old_analysis_table=old_analysis_table
            )
        else:
            analysis_table = self._analysis_table_from_dataset(
                to_analyse, old_analysis_table
            )
        return analysis_table

    def _analysis_table_from_table(
        self, analyze_from: Table, old_analysis_table: Table | None
    ) -> Table:
        """Create or validate the analysis table schema from a PixelTable table.

        Args:
            analyze_from: The source table with vectors and predictions.
            old_analysis_table: Existing result table when resuming, or None.

        Returns:
            The analysis table populated with source rows and any existing analyses.

        Raises:
            ValueError: If the source or result table has an incompatible schema.
        """
        minimal_schema: dict[str, Any] = self._MINIMAL_SCHEMA.copy()
        if self.label_key is not None:
            minimal_schema[self.label_key] = pxt.String
        if self.cluster_key is not None:
            minimal_schema[self.cluster_key] = pxt.Int
        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        analysis_table = get_valid_table(
            table=old_analysis_table
            if old_analysis_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )

        if self.vectorized_key not in analyze_from.columns():
            raise ValueError(
                f"Source table does not contain "
                f"the required column {self.vectorized_key}."
            )

        analysis_table_cols = analysis_table.columns()
        if self.analysis_key not in analysis_table_cols:
            analysis_table.add_column(
                if_exists="error", **{self.analysis_key: pxt.Json}
            )

        if self.include_vectorized_in_table:
            validate_vector_column(analyze_from, self.vectorized_key)
            source_schema = analyze_from.select().schema
            for key in (self.vectorized_key, self.prediction_key, self.target_key):
                if key is not None and key not in analysis_table_cols:
                    analysis_table.add_column(**{key: source_schema[key]})  # type: ignore[arg-type]

        if analysis_table.count() > 0:
            to_analyze_indices = set(
                [
                    row["idx_vector"]
                    for row in analyze_from.select(analyze_from.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            already_in_analysis = set(
                [
                    row["idx_vector"]
                    for row in analysis_table.select(analysis_table.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            still_to_add = to_analyze_indices.difference(already_in_analysis)
            if not still_to_add:
                logger.info(
                    f"The analysis table is already initialized in {self.table_path}"
                )
                return analysis_table

        col_list = [
            "idx",
            self.vectorized_key,
            self.prediction_key,
        ]
        analyze_from_cols = analyze_from.columns()
        if self.to_keep_schema is not None:
            col_list.extend(list(self.to_keep_schema.keys()))
        if self.target_key is not None and self.target_key in analyze_from_cols:
            col_list.append(self.target_key)
        if self.cluster_key is not None and self.cluster_key in analyze_from_cols:
            col_list.append(self.cluster_key)
        if self.label_key is not None and self.label_key in analyze_from_cols:
            col_list.append(self.label_key)

        self._add_rows_to_analysis_table_from_dataset(
            analyze_from=GoldPxtTorchDataset(
                analyze_from.select(
                    *[
                        get_expr_from_column_name(analyze_from, col)
                        for col in dict.fromkeys(col_list + ["idx_vector"])
                    ]
                ),
                keep_cache=False,
            ),
            analysis_table=analysis_table,
            include_vectorized=self.include_vectorized_in_table,
        )

        return analysis_table

    def _analysis_table_from_dataset(
        self, analyze_from: Dataset, old_analysis_table: Table | None
    ) -> Table:
        """Create or validate the analysis table schema from a PyTorch Dataset.

        Args:
            analyze_from: The source dataset with vectors and predictions.
            old_analysis_table: Existing result table when resuming, or None.

        Returns:
            The analysis table populated with source rows and any existing analyses.
            Dataset inputs always retain their vectors, prediction and target in the result table.

        Raises:
            ValueError: If the result table has an incompatible schema.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()
        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema
        if self.label_key is not None:
            minimal_schema[self.label_key] = pxt.String
        if self.cluster_key is not None:
            minimal_schema[self.cluster_key] = pxt.Int

        analysis_table = get_valid_table(
            table=old_analysis_table
            if old_analysis_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )

        analysis_table_cols = analysis_table.columns()
        if (
            self.vectorized_key not in analysis_table_cols
            or self.prediction_key not in analysis_table_cols
            or (
                self.target_key is not None
                and self.target_key not in analysis_table_cols
            )
        ):
            sample = get_dataset_sample_dict(
                analyze_from,
                collate_fn=self.collate_fn,
                expected=[self.vectorized_key],
            )

            to_add_as_col = {self.prediction_key, self.vectorized_key}
            if self.target_key is not None:
                to_add_as_col.add(self.target_key)

            for col in to_add_as_col:
                if col in analysis_table_cols:
                    continue
                tensors = sample[col]
                is_target = col == self.target_key
                is_loss = col == self.prediction_key and self.analyzer.mode == "loss"
                scalar = is_loss or (col != self.vectorized_key and tensors.ndim == 1)
                validate_batched_tensor(
                    tensors,
                    1 if scalar else 2,
                    None,
                    col,
                    kind="integer" if is_target else "floating",
                )
                dtype = pxt.Int if is_target else pxt.Float
                column_type = (
                    dtype if scalar else pxt.Array[tuple(tensors.shape[1:]), dtype]  # type: ignore[misc]
                )
                analysis_table.add_columns({col: column_type})

        if self.analysis_key not in analysis_table_cols:
            analysis_table.add_column(
                if_exists="error", **{self.analysis_key: pxt.Json}
            )

        validate_vector_column(analysis_table, self.vectorized_key)
        schema = analysis_table.select().schema
        for key in (self.prediction_key, self.target_key):
            if key is not None and isinstance(schema[key], ArrayType):
                validate_vector_column(analysis_table, key)

        self._add_rows_to_analysis_table_from_dataset(
            analyze_from=analyze_from,
            analysis_table=analysis_table,
            include_vectorized=True,
        )

        return analysis_table

    def _add_rows_to_analysis_table_from_dataset(
        self,
        analyze_from: Dataset,
        analysis_table: Table,
        include_vectorized: bool = False,
    ) -> None:
        """Populate the analysis table in batches, preserving completed rows.

        Missing vector IDs default to row positions; missing sample IDs default to
        vector IDs. `max_batches` limits input batches examined before analysis.

        Args:
            analyze_from: The source dataset with vectors and predictions.
            analysis_table: The result table to populate.
            include_vectorized: Whether to copy the vectors into the result table.

        Raises:
            ValueError: If vectors or required metadata are missing or invalid.
        """
        dataloader = DataLoader(
            analyze_from,
            batch_size=(self.chunk or self.batch_size)
            if isinstance(analyze_from, GoldPxtTorchDataset)
            else self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        # the vectors already present in the analysis table will be excluded
        # from the batches to process to avoid duplicates and speed up processing
        to_exclude_from_batch = {
            int(row["idx_vector"])
            for row in analysis_table.select(analysis_table.idx_vector).collect()
        }

        ready_to_insert: list[dict[str, Any]] = []

        for batch_idx, batch in tqdm(
            enumerate(dataloader),
            desc="Initializing rows for the analysis table",
            total=len(dataloader) if hasattr(analyze_from, "__len__") else None,
        ):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
            vectors = batch[self.vectorized_key]
            predictions = batch[self.prediction_key]
            validate_batched_tensor(
                vectors, 2, None, self.vectorized_key, kind="floating"
            )
            validate_batched_tensor(
                predictions,
                1 if self.analyzer.mode == "loss" or predictions.ndim == 1 else 2,
                len(vectors),
                self.prediction_key,
                kind="floating",
            )
            if self.target_key is not None and self.target_key in batch:
                targets = batch[self.target_key]
                validate_batched_tensor(
                    targets,
                    1 if targets.ndim == 1 else 2,
                    len(vectors),
                    self.target_key,
                    kind="integer",
                )

            if "idx_vector" not in batch:
                starts = batch_idx * self.batch_size
                batch["idx_vector"] = [
                    starts + idx for idx in range(len(batch[self.vectorized_key]))
                ]

            if "idx" not in batch:
                batch["idx"] = batch["idx_vector"]

            for key in ("idx", "idx_vector"):
                indices = torch.as_tensor(batch[key])
                validate_batched_tensor(
                    indices, 1, len(batch[self.vectorized_key]), key, kind="integer"
                )
            # Remove the vectors already present in the analysis table to avoid duplicates and speed up processing
            if to_exclude_from_batch:
                batch = filter_batch_from_indices(
                    batch,
                    to_exclude_from_batch,
                    index_key="idx_vector",
                )

                if len(batch) == 0:
                    continue

            if self.analysis_key not in batch:
                batch[self.analysis_key] = [
                    None for _ in range(len(batch[self.vectorized_key]))
                ]

            # add newly added vectors to the exclusion set to avoid duplicates in the next batches
            to_exclude_from_batch.update(
                [
                    int(idx.item() if isinstance(idx, torch.Tensor) else idx)
                    for idx in batch["idx_vector"]
                ]
            )
            to_insert_keys = ["idx", self.analysis_key]
            if self.to_keep_schema is not None:
                to_insert_keys.extend(list(self.to_keep_schema.keys()))
            if self.cluster_key is not None and self.cluster_key in batch:
                to_insert_keys.append(self.cluster_key)
            if self.label_key is not None and self.label_key in batch:
                to_insert_keys.append(self.label_key)
            if include_vectorized:
                to_insert_keys.append(self.vectorized_key)
                to_insert_keys.append(self.prediction_key)
                if self.target_key is not None:
                    to_insert_keys.append(self.target_key)
            for key in to_insert_keys:
                value = batch[key]
                if isinstance(value, torch.Tensor) and isinstance(
                    analysis_table.select().schema[key], ArrayType
                ):
                    if value.dtype == torch.bfloat16:
                        value = value.float()
                    batch[key] = value.detach().cpu().numpy()

            batch_as_list = make_batch_ready_for_table(
                batch,
                to_insert_keys,
                "idx_vector",
            )

            ready_to_insert.extend(batch_as_list)
            if len(ready_to_insert) >= self.min_pxt_insert_size:
                analysis_table.insert(ready_to_insert)
                ready_to_insert = []

        if ready_to_insert:
            analysis_table.insert(ready_to_insert)

    def _distributed_analyze(self, analysis_table: Table, to_analyse: Table) -> None:
        """Run distributed analysis.

        Args:
            analysis_table: The table in which to store prediction analysis.
            to_analyse: The source table containing query vectors.

        Raises:
            NotImplementedError: Distributed analysis is unavailable.
        """
        raise NotImplementedError("Distributed prediction analysis is not implemented.")

    def _sequential_analyze(self, analysis_table: Table, to_analyse: Table) -> None:
        """Analyze staged vectors independently for each label.

        Args:
            analysis_table: Destination table with staged vector IDs and predictions.
            to_analyse: Source table containing vectors.

        Raises:
            ValueError: If a label has no configured analysis tool.
        """
        labels: list[str | None]
        if self.label_key is not None:
            label_col = get_expr_from_column_name(analysis_table, self.label_key)
            labels = [
                row[self.label_key]
                for row in analysis_table.select(label_col).distinct().collect()
            ]
        else:
            labels = [None]

        for label in labels:
            label_scope = f" for label '{label}'" if label is not None else ""
            logger.info(f"Analyzing predictions{label_scope}")
            self._analyze_label(
                to_analyse,
                analysis_table,
                label,
            )

    def _analyze_label(
        self,
        analyze_from: Table,
        analysis_table: Table,
        label: str | None = None,
    ) -> None:
        """Analyze pending groups for one label, or all vectors without labels.

        Args:
            analyze_from: Source table containing vectors.
            analysis_table: Destination table containing predictions and results.
            label: Label to analyze, or None when grouping without labels.

        Raises:
            ValueError: If a completed group used a different tool configuration.
        """
        label_scope = ""
        label_pool: Table | Query = analysis_table
        if label is not None:
            assert self.label_key is not None
            label_col = get_expr_from_column_name(analysis_table, self.label_key)
            label_pool = analysis_table.where(label_col == label)
            label_scope = f" for label '{label}'"

        if self.cluster_key is not None:
            cluster_col = get_expr_from_column_name(analysis_table, self.cluster_key)
            clusters = sorted(
                row[self.cluster_key]
                for row in label_pool.select(cluster_col).distinct().collect()
            )
        else:
            clusters = [None]

        analysis_col = get_expr_from_column_name(analysis_table, self.analysis_key)
        for cluster in clusters:
            cluster_scope = (
                f" for cluster {cluster}"
                if cluster is not None
                else " for all clusters"
            )
            pending_filter = analysis_col == None  # noqa: E711
            if cluster is not None:
                assert cluster_col is not None
                pending_filter = pending_filter & (cluster_col == cluster)
            if label is not None:
                assert label_col is not None
                pending_filter = pending_filter & (label_col == label)

            pending_ids = {
                int(row["idx_vector"])
                for row in analysis_table.select(analysis_table.idx_vector)
                .where(pending_filter)
                .collect()
            }
            if not pending_ids:
                logger.info(
                    f"No pending vectors to analyze{label_scope}{cluster_scope}"
                )
                continue

            logger.info(f"Analyzing predictions{label_scope}{cluster_scope}")
            self._analyze_group(
                analyze_from=analyze_from,
                analysis_table=analysis_table,
                label=label,
                cluster=cluster,
            )

    def _analyze_group(
        self,
        analyze_from: Table,
        analysis_table: Table,
        label: str | None = None,
        cluster: int | None = None,
    ) -> None:
        """Analyze pending vectors for group.

        The vectors in the group depend on the label and cluster. The analysis tool is called once per chunk of vectors.

        Even when a group already have element completed, the analysis is run again
        to complete the missing vectors.
        """
        pending_filter = None

        label_scope = ""
        if label is not None:
            assert self.label_key is not None
            label_col = get_expr_from_column_name(analysis_table, self.label_key)
            label_filter = label_col == label
            pending_filter = label_filter
            label_scope = f" for label '{label}'"

        cluster_scope = ""
        if cluster is not None:
            assert self.cluster_key is not None
            cluster_col = get_expr_from_column_name(analysis_table, self.cluster_key)
            cluster_filter = cluster_col == cluster
            pending_filter = (
                cluster_filter
                if pending_filter is None
                else pending_filter & cluster_filter
            )
            cluster_scope = f" for cluster {cluster}"

        analysis_pool = (
            analysis_table.where(pending_filter)
            if pending_filter is not None
            else analysis_table
        )

        # run the analysis per chunk for all clusters of this label
        sample_per_vector_idx = {
            int(row["idx_vector"]): int(row["idx"])
            for row in analysis_pool.select(
                analysis_table.idx_vector, analysis_table.idx
            ).collect()
        }
        chunk_assignment = get_random_chunk_assignment(
            to_chunk=sorted(sample_per_vector_idx.keys()),
            max_chunk_size=self.chunk,
            random_state=self.random_state if self.random_state is not None else 0,
        )

        prediction_analyses = []

        vectorized_col = get_expr_from_column_name(analyze_from, self.vectorized_key)
        prediction_col = get_expr_from_column_name(analyze_from, self.prediction_key)
        target_col = (
            get_expr_from_column_name(analyze_from, self.target_key)
            if self.target_key is not None
            else None
        )
        for chunk_id, chunk_vector_indices in enumerate(chunk_assignment):
            logger.info(
                f"Analyzing {len(chunk_vector_indices)} vectors{label_scope}{cluster_scope} "
                f"from chunk {chunk_id}"
            )
            col_to_select = [analyze_from.idx_vector, vectorized_col, prediction_col]
            if self.target_key is not None:
                assert target_col is not None
                col_to_select.append(target_col)

            to_analyse_from = analyze_from.where(
                analyze_from.idx_vector.isin(chunk_vector_indices)
            ).select(*col_to_select)
            to_analyze_for_chunk = to_analyse_from.order_by(
                analyze_from.idx_vector
            ).collect()

            vectors = torch.stack(
                [
                    torch.as_tensor(row[self.vectorized_key])
                    for row in to_analyze_for_chunk
                ],
                dim=0,
            )
            preds = torch.stack(
                [
                    torch.as_tensor(row[self.prediction_key])
                    for row in to_analyze_for_chunk
                ],
                dim=0,
            )
            targets = None
            if self.target_key is not None:
                targets = torch.stack(
                    [
                        torch.as_tensor(row[self.target_key])
                        for row in to_analyze_for_chunk
                    ],
                    dim=0,
                )

            prediction_analyses.append(
                self.analyzer.analyse(
                    vectors,
                    preds,
                    targets,
                )
            )
            logger.info(
                f"Analyzed {len(chunk_vector_indices)} vectors after the current chunk{label_scope}"
            )

        # combine the analyses for all chunks of this label and store the results in the analysis table
        combined_analysis = PredictionAnalysis.from_analyses(prediction_analyses)
        vector_indices, sample_indices = zip(
            *[
                (vector_idx, sample_per_vector_idx[vector_idx])
                for chunk in chunk_assignment
                for vector_idx in chunk
            ]
        )
        analysis_table.batch_update(
            [
                {
                    "idx_vector": idx_vector,
                    self.analysis_key: {
                        "analysis": combined_analysis.to_dict(),
                        "vector_indices": vector_indices,
                        "sample_indices": sample_indices,
                    },
                }
                for idx_vector in vector_indices
            ]
        )

    @staticmethod
    def get_prediction_analyses(
        analysed: Table,
        analysis_key: str = "analysis",
        label_key: str | None = None,
        label: str | None = None,
        cluster_key: str | None = None,
        cluster_idx: int | None = None,
        sort_by: Literal["score", "variance"] = "score",
        threshold: float | None = None,
        k: int | None = None,
        best: bool = True,
    ) -> list[dict[str, torch.Tensor | PredictionAnalysis]]:
        """Get prediction analyses with sample and vectors information from a PixelTable table.

        Args:
            analysed: The PixelTable table containing the prediction analyses.
            analysis_key: The column name in the table where the prediction analyses are stored.
            label_key: The column name in the table where the labels are stored.
            label: The label to filter the analyses by. If None, analyses for all labels are returned.
            cluster_key: The column name in the table where the cluster indices are stored.
            cluster_idx: The cluster index to filter the analyses by. If None, analyses for all clusters are returned.
            sort_by: The metric to sort the analyses by. Must be either "score" or "variance".
            threshold: The threshold value to filter the analyses by. If None, no filtering is applied.
            k: The number of top analyses to return. If None, all analyses are returned.
            best: If True, return the top k analyses with the highest values of the specified metric.
                If False, return the top k analyses with the lowest values of the specified
                metric. This is also used to define the order of elements.
        """
        validate_scalar(
            k, "k", kind="integer", require_nonnegative=True, allow_none=True
        )
        validate_scalar(threshold, "threshold", kind="real", allow_none=True)

        analysis_col = get_expr_from_column_name(analysed, analysis_key)
        filter = analysis_col != None  # noqa: E711

        if label is not None:
            if label_key is None:
                raise ValueError("label_key must be provided when filtering by label.")
            label_col = get_expr_from_column_name(analysed, label_key)
            filter = filter & (label_col == label)

        if cluster_idx is not None:
            if cluster_key is None:
                raise ValueError(
                    "cluster_key must be provided when filtering by cluster."
                )
            cluster_col = get_expr_from_column_name(analysed, cluster_key)
            filter = filter & (cluster_col == cluster_idx)

        prediction_analyses: list[dict[str, torch.Tensor | PredictionAnalysis]] = [
            {
                "vector_indices": torch.as_tensor(row[analysis_key]["vector_indices"]),
                "sample_indices": torch.as_tensor(row[analysis_key]["sample_indices"]),
                "analysis": PredictionAnalysis.from_dict(row[analysis_key]["analysis"]),
            }
            for row in analysed.select(analysis_col).where(filter).distinct().collect()
            if row[analysis_key] is not None
        ]

        def get_decision_value(
            analysis: dict[str, torch.Tensor | PredictionAnalysis],
        ) -> float:
            """closure to get the value to sort or threshold by from the analysis dictionary"""
            prediction_analysis = analysis["analysis"]
            assert isinstance(prediction_analysis, PredictionAnalysis)
            if sort_by == "score":
                return prediction_analysis.score
            elif sort_by == "variance":
                return prediction_analysis.variance
            else:
                raise ValueError(
                    f"Invalid sort_by value: {sort_by}. Must be 'score' or 'variance'."
                )

        if threshold is not None:
            prediction_analyses = [
                analysis
                for analysis in prediction_analyses
                if (
                    get_decision_value(analysis) >= threshold
                    if best
                    else get_decision_value(analysis) <= threshold
                )
            ]

        prediction_analyses.sort(key=get_decision_value, reverse=best)

        if k is not None:
            prediction_analyses = prediction_analyses[:k]

        return prediction_analyses
