"""Analyze prediction severity for vectorized samples within semantic clusters.

Use this stage after vectorization and, when grouping by cluster, after
`goldener.clusterize.GoldClusterizer`. Tensor tools compute per-vector severity
and group summaries. Dataset and table orchestration persist the results.

- `GoldPredictionAnalysisTool` defines the tensor interface for analyzing a group
  of vectors and their predictions.
- `GoldTorchPredictionAnalysisTool` computes severity from losses or class
  probabilities and summarizes the scores for the group.
- `GoldPredictionAnalyzer` persists analysis per vector and retrieves group
  summaries with member scores by vector or sample ID.
- `PredictionAnalysis` and `ClusterAnalysis` describe tool and retrieval results.
"""

from __future__ import annotations

import json
import logging
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import chain
from typing import Any, Callable, Literal

import numpy as np
import pixeltable as pxt
import torch
from pixeltable import Error
from pixeltable.catalog import Table
from pixeltable.type_system import ArrayType
from torch.utils.data import DataLoader, Dataset

from goldener.do import GoldDoerWithTable
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    check_pxt_table_has_primary_key,
    get_expr_from_column_name,
    get_valid_table,
)
from goldener.utils import validate_batched_tensor, validate_scalar

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PredictionAnalysis:
    """Tensor results for one cluster analysis.

    Attributes:
        cluster_score: Mean severity over all vectors in the cluster.
        vector_scores: One severity per input vector, with larger values worse.
        details: JSON-safe summary fields, including population variance and range.
    """

    cluster_score: float
    vector_scores: torch.Tensor
    details: dict[str, Any]


@dataclass(frozen=True)
class ClusterAnalysis:
    """Persisted summary and ranked members for one analysis group.

    Attributes:
        scope_id: Optional caller-supplied scope identifying a clustering fit.
        label: Optional string label for this group.
        cluster_idx: Cluster ID, or None when cluster grouping is disabled.
        n_vectors: Number of analyzed vector rows.
        n_samples: Number of distinct sample IDs represented.
        cluster_score: Mean vector severity for the group.
        details: JSON-safe aggregate details.
        member_scores: Selected vector or sample IDs mapped to severity in descending order.
    """

    scope_id: int | None
    label: str | None
    cluster_idx: int | None
    n_vectors: int
    n_samples: int
    cluster_score: float
    details: dict[str, Any]
    member_scores: dict[int, float]


class GoldPredictionAnalysisTool(ABC):
    """Compute per-vector severity and one summary for a vector group."""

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

        Returns:
            A group score, one score per vector in input order, and JSON-safe details.
        """


class GoldTorchPredictionAnalysisTool(GoldPredictionAnalysisTool):
    """Compute deterministic loss or probability-based prediction severity.

    Loss values are already severity scores. Probability mode uses `1 - p(true)`
    when targets are present and `1 - max(p)` as uncertainty otherwise.

    Attributes:
        mode: Whether predictions are scalar losses or class probabilities.
    """

    def __init__(self, mode: Literal["loss", "probability"] = "loss") -> None:
        """Select the prediction interpretation used to calculate severity.

        Args:
            mode: `"loss"` expects one scalar per vector. `"probability"` expects
                normalized class probabilities and accepts integer or one-hot targets.

        Raises:
            ValueError: If `mode` is unsupported.
        """
        if mode not in ("loss", "probability"):
            raise ValueError("mode must be 'loss' or 'probability'.")
        self.mode = mode

    def analyse(
        self,
        x: torch.Tensor,
        preds: torch.Tensor,
        target: torch.Tensor | None = None,
    ) -> PredictionAnalysis:
        """Return one severity score per vector and statistics for the group.

        Args:
            x: Finite floating tensor shaped `(num_vectors, feature_dim)`.
            preds: Finite scalar losses shaped `(num_vectors,)` or class
                probabilities shaped `(num_vectors, num_classes)`.
            target: Optional integer class indices shaped `(num_vectors,)` or
                one-hot values with the same shape as probability predictions.
                Ignored in loss mode.

        Returns:
            A mean cluster score, per-vector scores, and JSON-safe statistics.

        Raises:
            ValueError: If tensor shapes, values, probabilities, or targets are invalid.
        """
        validate_batched_tensor(x, 2, None, self.__class__.__name__, kind="floating")
        if not torch.isfinite(x).all():
            raise ValueError("x must contain only finite values.")
        if not isinstance(preds, torch.Tensor) or not preds.dtype.is_floating_point:
            raise ValueError("preds must be a floating tensor.")
        if not torch.isfinite(preds).all():
            raise ValueError("preds must contain only finite values.")

        if self.mode == "loss":
            if preds.ndim != 1 or len(preds) != len(x):
                raise ValueError("loss predictions must have shape (num_vectors,).")
            compute_dtype = (
                torch.float64
                if preds.dtype == torch.float64 and x.device.type != "mps"
                else torch.float32
            )
            scores = preds.to(device=x.device, dtype=compute_dtype)
        else:
            if preds.ndim != 2 or preds.shape[0] != len(x) or preds.shape[1] < 2:
                raise ValueError(
                    "probability predictions must have shape (num_vectors, num_classes) "
                    "with at least two classes."
                )
            compute_dtype = (
                torch.float64
                if preds.dtype == torch.float64 and x.device.type != "mps"
                else torch.float32
            )
            probs = preds.to(device=x.device, dtype=compute_dtype)
            tolerance = {torch.float16: 1e-3, torch.bfloat16: 8e-3}.get(
                preds.dtype, 1e-6
            )
            if (
                (probs < 0).any()
                or (probs > 1).any()
                or not torch.allclose(
                    probs.sum(dim=1),
                    torch.ones(len(x), device=x.device, dtype=probs.dtype),
                    rtol=0,
                    atol=tolerance,
                )
            ):
                raise ValueError(
                    "probability rows must be normalized values in [0, 1]."
                )
            if target is None:
                scores = 1 - probs.max(dim=1).values
            else:
                if not isinstance(target, torch.Tensor):
                    raise ValueError("target must be a tensor.")
                if target.dtype.is_complex:
                    raise ValueError("target values must be real.")
                if target.ndim == 1:
                    if len(target) != len(x) or target.dtype not in (
                        torch.int8,
                        torch.int16,
                        torch.int32,
                        torch.int64,
                        torch.uint8,
                    ):
                        raise ValueError(
                            "integer targets must have shape (num_vectors,)."
                        )
                    if ((target < 0) | (target >= probs.shape[1])).any():
                        raise ValueError(
                            "target class indices are outside the probability width."
                        )
                    true_prob = probs.gather(
                        1, target.to(x.device, torch.int64)[:, None]
                    ).squeeze(1)
                elif target.ndim == 2 and target.shape == probs.shape:
                    target_float = target.to(device=x.device, dtype=probs.dtype)
                    if (
                        not torch.isfinite(target_float).all()
                        or ((target_float != 0) & (target_float != 1)).any()
                        or not torch.all(target_float.sum(dim=1) == 1)
                    ):
                        raise ValueError(
                            "one-hot targets must contain exactly one active class per row."
                        )
                    true_prob = (probs * target_float).sum(dim=1)
                else:
                    raise ValueError(
                        "target must have shape (num_vectors,) or match preds."
                    )
                scores = 1 - true_prob

        if not torch.isfinite(scores).all():
            raise ValueError("computed vector scores must be finite.")
        mean = scores.mean()
        details = {
            "n_vectors": int(len(scores)),
            "cluster_score": float(mean.item()),
            "variance": float(scores.var(unbiased=False).item()),
            "min": float(scores.min().item()),
            "max": float(scores.max().item()),
            "mode": self.mode,
        }
        if not all(
            math.isfinite(value)
            for value in details.values()
            if isinstance(value, float)
        ):
            raise ValueError("computed analysis statistics must be finite.")
        return PredictionAnalysis(float(mean.item()), scores, details)


class GoldPredictionAnalyzer(GoldDoerWithTable):
    """Persist prediction analysis for groups of vectorized samples.

    The GoldPredictionAnalyzer processes a dataset or PixelTable table to analyze
    predictions using a prediction analysis tool. Vectors, predictions, optional
    targets, and grouping columns are staged in a local PixelTable table (specified
    by `table_path`) before analysis. Results are stored as JSON per vector so that
    repeated calls reuse completed groups without duplicating or recomputing them.

    Analysis operates in sequential (single-process) mode. The table schema is
    created or validated automatically and includes `idx` and `idx_vector` to link
    results to source samples and vectors. Each group is analyzed as a unit, and the
    default tool weights all vectors in a group equally.

    Dataset tensors are converted to NumPy arrays for storage. The analyzer casts
    `bfloat16` values to `float32` because PixelTable does not support `bfloat16`
    arrays. With the built-in probability tool, it renormalizes `bfloat16`
    probability rows in `[0, 1]` whose sum is within `0.008` of one.

    Attributes:
        table_path: Path to the PixelTable table where analysis results will be stored locally.
        analysis_tool: Prediction analysis tool. Defaults to scalar loss severity.
        label_key: Optional column used to group vectors by label. Defaults to None.
        vectorized_key: Key containing vectorized data for analysis. Defaults to "vectorized".
        prediction_key: Key containing losses or class probabilities. Defaults to "performance".
        target_key: Optional column containing class targets. Defaults to None.
        cluster_key: Column containing integer cluster IDs. Defaults to "cluster".
            None pools rows within each scope and label.
        scope_key: Optional integer column identifying a clustering fit. Defaults to None.
        analysis_key: Column name for JSON analysis results. Defaults to "analysis".
        target_to_label: Optional mapping from target tuples to string labels.
            Requires `label_key` and `target_key`.
        exclude_labels: Labels omitted before grouping. Defaults to an empty set.
        chunk: Positive integer maximum number of source Table rows read together
            during staging. Defaults to None, which uses `min_pxt_insert_size`.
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
        max_batches: Nonnegative integer limit on the number of pending groups analyzed
            per call. Defaults to None, which analyzes all pending groups. Zero stages
            inputs for a later call.
    """

    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }

    def __init__(
        self,
        table_path: str,
        cluster_key: str | None = "cluster",
        vectorized_key: str = "vectorized",
        prediction_key: str = "performance",
        analysis_key: str = "analysis",
        label_key: str | None = None,
        target_to_label: dict[tuple[int, ...], str] | None = None,
        exclude_labels: set[str] | None = None,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        chunk: int | None = None,
        collate_fn: Callable | None = None,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        max_batches: int | None = None,
        analysis_tool: GoldPredictionAnalysisTool | None = None,
        target_key: str | None = None,
        scope_key: str | None = None,
        drop_table: bool = False,
    ) -> None:
        """Initialize the GoldPredictionAnalyzer.

        Args:
            table_path: Path to store the PixelTable table.
            cluster_key: Integer cluster column, or None to pool by label and scope.
            vectorized_key: Input vector column/key. Table input also requires `idx`
                and `idx_vector`. Dataset input preserves them when present, otherwise
                row positions supply `idx_vector` and then `idx`.
            prediction_key: Input column containing a scalar loss or class probabilities.
            analysis_key: Output column for JSON analysis results.
            label_key: Optional label column for grouping vectors.
            target_to_label: Optional target tuple to string mapping. Requires both
                `label_key` and `target_key`.
            exclude_labels: Labels excluded before group analysis.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Positive integer minimum number of source rows to
                accumulate before inserting into PixelTable. Defaults to 100.
            chunk: Positive integer maximum number of source Table rows read together
                during staging. Defaults to None, which uses `min_pxt_insert_size`.
            collate_fn: Optional collate function for the DataLoader.
                If None, `collate_keeping_sequences_as_sequences` is used.
            batch_size: Positive integer batch size used for dataset ingestion. Defaults to 1.
            num_workers: Nonnegative integer number of workers for the PyTorch DataLoader.
                Defaults to 0.
            allow_existing: Whether to allow using an existing table. Defaults to True.
            distribute: Whether to use distributed analysis. Only False is supported. Defaults to False.
            max_batches: Nonnegative integer limit on pending groups analyzed per call.
                Defaults to None for all groups. Zero stages inputs only.
            analysis_tool: Prediction analysis tool. Defaults to scalar loss severity.
            target_key: Optional numeric class target column.
            scope_key: Optional integer identifier for independently fitted cluster sets.
            drop_table: Whether to drop the table after dataset creation when using
                `analyze_in_dataset`. Defaults to False.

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
            allow_zero=True,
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
        self.cluster_key = cluster_key
        self.vectorized_key = vectorized_key
        self.prediction_key = prediction_key
        self.analysis_key = analysis_key
        self.target_key = target_key
        self.scope_key = scope_key
        self.target_to_label = target_to_label
        self.exclude_labels = exclude_labels or set()
        self.chunk = chunk
        self.analysis_tool = (
            analysis_tool
            if analysis_tool is not None
            else GoldTorchPredictionAnalysisTool()
        )
        if to_keep_schema is not None and analysis_key in to_keep_schema:
            raise ValueError("to_keep_schema cannot redefine the analysis_key column.")
        if exclude_labels and label_key is None:
            raise ValueError("label_key is required when exclude_labels is provided.")
        if self.target_to_label is not None and (
            label_key is None or target_key is None
        ):
            raise ValueError("target_to_label requires both label_key and target_key.")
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
        """Analyze predictions and store results in a PixelTable table.

        The analysis tool processes each group of already vectorized representations
        and stores results in the table specified by `table_path`.

        This method is idempotent. Repeated calls reuse completed groups. Inputs,
        tool state, and analysis settings must remain unchanged when resuming.
        `max_batches` limits the number of pending groups analyzed after staging.
        Increase or remove the limit to analyze further groups on subsequent calls.

        Args:
            to_analyse: Dataset or Table to analyze. Dataset items must contain a 1D
                floating vector under `vectorized_key` and its prediction under
                `prediction_key`. Collation must produce vectors shaped
                `(batch_size, feature_dim)` and predictions with one row per vector.
                Missing `idx_vector` values default to row positions, and missing
                `idx` values default to vector IDs. Table inputs require both ID
                columns. Vector IDs must be unique. Both inputs require configured
                cluster, scope, target, and retained columns. A configured label
                column is required unless `target_to_label` is supplied.

        Returns:
            A PixelTable Table containing JSON results in `analysis_key`, sample
            indices in `idx`, vector indices in `idx_vector`, and staged columns.
            Unprocessed vectors have null analysis values.

        Raises:
            ValueError: If inputs, the destination table, or analysis results are invalid.
        """
        analysis_table = self.setup_analysis_table(to_analyse)
        self._sequential_analyze(analysis_table)
        return analysis_table

    def analyze_in_dataset(self, to_analyse: Dataset | Table) -> GoldPxtTorchDataset:
        """Analyze predictions and return a GoldPxtTorchDataset.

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
            A `GoldPxtTorchDataset` containing JSON results under `analysis_key`,
            sample IDs under `idx`, vector IDs under `idx_vector`, and staged columns.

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
            Existing results are preserved and new rows have null analysis values.
            This method stages rows without running the analysis tool.

        Raises:
            ValueError: If `allow_existing` is False and the table already exists,
                or the source or existing table is incompatible with the analysis.
        """
        logger.info("Loading the existing analysis table from %s", self.table_path)
        try:
            old_analysis_table = pxt.get_table(self.table_path, if_not_exists="ignore")
        except Error:
            logger.info("No existing analysis table from %s", self.table_path)
            old_analysis_table = None

        if old_analysis_table is not None:
            if not self.allow_existing:
                raise ValueError(
                    f"Table at path {self.table_path} already exists and allow_existing is set to False."
                )
            check_pxt_table_has_primary_key(old_analysis_table, {"idx_vector"})

        schema: dict[str, Any] = self._MINIMAL_SCHEMA.copy()
        schema[self.analysis_key] = pxt.Json
        if self.cluster_key is not None:
            schema[self.cluster_key] = pxt.Int
        if self.label_key is not None:
            schema[self.label_key] = pxt.String
        if self.scope_key is not None:
            schema[self.scope_key] = pxt.Int
        destination = (
            old_analysis_table if old_analysis_table is not None else self.table_path
        )
        if isinstance(to_analyse, Table):
            return self._analysis_table_from_table(to_analyse, destination, schema)
        return self._analysis_table_from_dataset(to_analyse, destination, schema)

    def _analysis_table_from_table(
        self, analyze_from: Table, destination: Table | str, schema: dict[str, Any]
    ) -> Table:
        """Create or validate the analysis table schema from a PixelTable table."""
        source_schema = analyze_from.select().schema
        data_keys = [self.vectorized_key, self.prediction_key]
        if self.target_key is not None:
            data_keys.append(self.target_key)
        required = ["idx", "idx_vector", *data_keys]
        required.extend(
            key for key in (self.cluster_key, self.scope_key) if key is not None
        )
        if self.label_key is not None and (
            self.target_to_label is None or self.label_key in source_schema
        ):
            required.append(self.label_key)
        required.extend(self.to_keep_schema or {})
        if missing := set(required) - source_schema.keys():
            raise ValueError(f"Source table is missing required columns: {missing}.")
        if not isinstance(source_schema[self.vectorized_key], ArrayType):
            raise ValueError("vectorized_key must contain array vectors.")
        schema.update({key: source_schema[key] for key in data_keys})
        schema.update(self.to_keep_schema or {})
        analysis_table = get_valid_table(
            table=destination, minimal_schema=schema, primary_key="idx_vector"
        )
        query = analyze_from.select(
            *[
                get_expr_from_column_name(analyze_from, key)
                for key in dict.fromkeys(required)
            ]
        ).order_by(analyze_from.idx_vector)
        page_size = self.chunk or self.min_pxt_insert_size

        def source_batches() -> Iterator[list[dict[str, Any]]]:
            position = 0
            while page := query.limit(page_size, offset=position).collect():
                yield list(page)
                position += len(page)

        self._stage_analysis_rows(analysis_table, source_batches())
        return analysis_table

    def _analysis_table_from_dataset(
        self, analyze_from: Dataset, destination: Table | str, schema: dict[str, Any]
    ) -> Table:
        """Create or validate the analysis table schema from a PyTorch Dataset."""
        dataloader = DataLoader(
            analyze_from,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )
        batches = iter(dataloader)
        first_batch = next(batches, None)
        if first_batch is None:
            schema[self.vectorized_key] = ArrayType((1,), np.dtype("float32"))
            schema[self.prediction_key] = pxt.Float
            if self.target_key is not None:
                schema[self.target_key] = pxt.Int
        else:
            self._validate_dataset_batch(first_batch)
            vectors = torch.as_tensor(first_batch[self.vectorized_key])
            schema[self.vectorized_key] = self._array_schema(vectors[0])
            predictions = torch.as_tensor(first_batch[self.prediction_key])
            schema[self.prediction_key] = self._value_schema(predictions[0])
            if self.target_key is not None:
                targets = torch.as_tensor(first_batch[self.target_key])
                schema[self.target_key] = self._value_schema(targets[0])
        schema.update(self.to_keep_schema or {})
        analysis_table = get_valid_table(
            table=destination, minimal_schema=schema, primary_key="idx_vector"
        )

        def source_batches() -> Iterator[list[dict[str, Any]]]:
            if first_batch is None:
                return
            position = 0
            for batch in chain((first_batch,), batches):
                rows = self._dataset_batch_rows(batch, position)
                yield rows
                position += len(rows)

        self._stage_analysis_rows(analysis_table, source_batches())
        return analysis_table

    def _stage_analysis_rows(
        self, analysis_table: Table, source_batches: Iterable[list[dict[str, Any]]]
    ) -> None:
        """Populate the analysis table in batches, preserving the staged snapshot."""
        existing_ids = {
            int(row["idx_vector"])
            for row in analysis_table.select(analysis_table.idx_vector).collect()
        }
        analysis_col = get_expr_from_column_name(analysis_table, self.analysis_key)
        completed_payloads = (
            analysis_table.where(analysis_col != None)  # noqa: E711
            .select(analysis_col)
            .collect()
        )
        tool_id = self._analysis_tool_id()
        if any(
            row[self.analysis_key].get("analysis_tool") != tool_id
            for row in completed_payloads
        ):
            raise ValueError(
                "The analysis tool configuration changed; use a new table."
            )
        has_completed = bool(completed_payloads)
        seen_ids: set[int] = set()
        insert_buffer: list[dict[str, Any]] = []
        insert_size = self.min_pxt_insert_size

        for raw_rows in source_batches:
            normalized = [
                stored
                for row in raw_rows
                if (stored := self._normalized_row(row)) is not None
            ]
            if not normalized:
                continue
            page_ids = [int(row["idx_vector"]) for row in normalized]
            if len(page_ids) != len(set(page_ids)) or seen_ids.intersection(page_ids):
                raise ValueError("idx_vector values must be unique.")
            seen_ids.update(page_ids)
            old_rows = (
                analysis_table.where(analysis_table.idx_vector.isin(page_ids))
                .select()
                .collect()
            )
            old_by_id = {int(row["idx_vector"]): row for row in old_rows}
            for row in normalized:
                vector_id = int(row["idx_vector"])
                old = old_by_id.get(vector_id)
                if old is not None:
                    for key, value in row.items():
                        if key != self.analysis_key and not self._values_equal(
                            old.get(key), value
                        ):
                            raise ValueError(
                                "Resumed analysis inputs must match the staged snapshot."
                            )
                else:
                    if has_completed:
                        raise ValueError(
                            "Resumed analysis inputs must match the analyzed snapshot membership."
                        )
                    insert_buffer.append(row)
            while len(insert_buffer) >= insert_size:
                analysis_table.insert(insert_buffer[:insert_size])
                del insert_buffer[:insert_size]

        if insert_buffer:
            analysis_table.insert(insert_buffer)
        if existing_ids - seen_ids:
            raise ValueError(
                "Resumed analysis inputs must match the staged snapshot membership."
            )
        if has_completed and seen_ids != existing_ids:
            raise ValueError(
                "Resumed analysis inputs must match the analyzed snapshot membership."
            )

    def _dataset_batch_rows(
        self, batch: dict[str, Any], position: int
    ) -> list[dict[str, Any]]:
        self._validate_dataset_batch(batch)
        vectors = torch.as_tensor(batch[self.vectorized_key])
        predictions = torch.as_tensor(batch[self.prediction_key])
        raw_rows = []
        fallback = torch.arange(position, position + len(vectors))
        for offset in range(len(vectors)):
            row: dict[str, Any] = {
                "idx": batch.get("idx", batch.get("idx_vector", fallback))[offset],
                "idx_vector": batch.get("idx_vector", fallback)[offset],
                self.vectorized_key: self._storage_tensor(vectors[offset]),
                self.prediction_key: self._prediction_storage(predictions[offset]),
            }
            for key in (
                self.cluster_key,
                self.label_key,
                self.target_key,
                self.scope_key,
            ):
                if key is not None and key in batch:
                    row[key] = self._storage_tensor(batch[key][offset])
            for key in self.to_keep_schema or {}:
                if key not in batch:
                    raise ValueError(f"Dataset is missing retained column {key}.")
                row[key] = self._storage_tensor(batch[key][offset])
            raw_rows.append(row)
        return raw_rows

    def _prediction_storage(self, prediction: torch.Tensor) -> Any:
        if (
            prediction.dtype == torch.bfloat16
            and isinstance(self.analysis_tool, GoldTorchPredictionAnalysisTool)
            and self.analysis_tool.mode == "probability"
        ):
            prediction = prediction.to(torch.float32)
            mass = prediction.sum()
            if (
                torch.isfinite(prediction).all()
                and (prediction >= 0).all()
                and (prediction <= 1).all()
                and torch.isfinite(mass)
                and mass > 0
                and abs(float(mass) - 1.0) <= 8e-3
            ):
                prediction = prediction / mass
        return self._storage_tensor(prediction)

    def _validate_dataset_batch(self, batch: Any) -> None:
        if not isinstance(batch, dict):
            raise ValueError("Dataset items must collate to dictionaries.")
        required = [self.vectorized_key, self.prediction_key]
        required.extend(
            key
            for key in (self.cluster_key, self.target_key, self.scope_key)
            if key is not None
        )
        if self.label_key is not None and self.target_to_label is None:
            required.append(self.label_key)
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}.")

        vectors = torch.as_tensor(batch[self.vectorized_key])
        predictions = torch.as_tensor(batch[self.prediction_key])
        validate_batched_tensor(
            vectors, 2, None, self.__class__.__name__, kind="floating"
        )
        if predictions.ndim == 0 or predictions.shape[0] != vectors.shape[0]:
            raise ValueError("predictions must align with vectors.")
        for key in (self.cluster_key, self.label_key, self.target_key, self.scope_key):
            if key is not None and key in batch and len(batch[key]) != len(vectors):
                raise ValueError(f"{key} values must align with vectors.")

    @staticmethod
    def _storage_tensor(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if value.dtype == torch.bfloat16:
                value = value.to(torch.float32)
            value = value.detach().cpu().numpy()
        if isinstance(value, np.ndarray) and value.ndim == 0:
            return value.item()
        if isinstance(value, np.generic):
            return value.item()
        return value

    @staticmethod
    def _array_schema(value: torch.Tensor) -> ArrayType:
        stored = GoldPredictionAnalyzer._storage_tensor(value)
        return ArrayType(tuple(stored.shape), stored.dtype)

    @staticmethod
    def _value_schema(value: torch.Tensor) -> Any:
        stored = GoldPredictionAnalyzer._storage_tensor(value)
        if not isinstance(stored, np.ndarray):
            return pxt.Int if isinstance(stored, (int, np.integer)) else pxt.Float
        return ArrayType(tuple(stored.shape), stored.dtype)

    def _normalized_row(self, row: dict[str, Any]) -> dict[str, Any] | None:
        vector = np.asarray(row[self.vectorized_key])
        pred = np.asarray(row[self.prediction_key])
        if (
            vector.ndim != 1
            or not np.issubdtype(vector.dtype, np.floating)
            or not np.isfinite(vector).all()
        ):
            raise ValueError("each vector must be a finite floating 1D array.")
        if not np.issubdtype(pred.dtype, np.floating):
            raise ValueError("predictions must contain floating values.")
        if not np.isfinite(pred).all():
            raise ValueError("predictions must contain only finite values.")
        idx_vector = self._index_value(row["idx_vector"], "idx_vector")
        idx = self._index_value(row["idx"], "idx")
        normalized = {
            "idx": idx,
            "idx_vector": idx_vector,
            self.vectorized_key: vector,
            self.prediction_key: pred.item() if pred.ndim == 0 else pred,
            self.analysis_key: None,
        }
        for key in (self.cluster_key, self.label_key, self.target_key, self.scope_key):
            if key is not None:
                value = row.get(key)
                if isinstance(value, np.ndarray) and value.ndim == 0:
                    value = value.item()
                normalized[key] = value
        if self.label_key is not None:
            normalized[self.label_key] = self._label(normalized)
            if normalized[self.label_key] in self.exclude_labels:
                return None
        for key in self.to_keep_schema or {}:
            if key in row and key not in normalized:
                normalized[key] = self._storage_tensor(row[key])
        return normalized

    @staticmethod
    def _index_value(value: Any, name: str) -> int:
        if isinstance(value, torch.Tensor):
            if value.ndim != 0 or value.dtype not in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                raise ValueError(f"{name} values must be integers.")
            value = value.item()
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} values must be integers.")
        return value

    @staticmethod
    def _values_equal(left: Any, right: Any) -> bool:
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            return np.array_equal(left, right)
        return left == right

    def _sequential_analyze(self, analysis_table: Table) -> None:
        """Analyze pending groups and write each completed group by vector ID."""
        metadata_columns = ["idx_vector", "idx", self.analysis_key]
        metadata_columns.extend(
            key
            for key in (self.cluster_key, self.label_key, self.scope_key)
            if key is not None
        )
        metadata = analysis_table.select(
            *[
                get_expr_from_column_name(analysis_table, key)
                for key in metadata_columns
            ]
        ).collect()
        grouped: dict[
            tuple[int | None, str | None, int | None], list[dict[str, Any]]
        ] = defaultdict(list)
        for row in metadata:
            grouped[self._group_key(row)].append(row)

        pending_groups: list[
            tuple[tuple[int | None, str | None, int | None], list[dict[str, Any]]]
        ] = []
        for key, members in grouped.items():
            done = [row[self.analysis_key] is not None for row in members]
            if any(done) and not all(done):
                raise ValueError("An analysis group is only partially complete.")
            if not all(done) and key[1] not in self.exclude_labels:
                pending_groups.append((key, members))

        pending_groups.sort(key=lambda item: str(item[0]))
        for batch_idx, (key, members) in enumerate(pending_groups):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
            self._analyze_group(analysis_table, key, members)
            label_scope = f" for label '{key[1]}'" if key[1] is not None else ""
            logger.info(
                "Analyzed %d vectors%s in cluster %s, scope %s",
                len(members),
                label_scope,
                key[2],
                key[0],
            )

    def _analyze_group(
        self,
        analysis_table: Table,
        key: tuple[int | None, str | None, int | None],
        member_metadata: list[dict[str, Any]],
    ) -> None:
        """Analyze all vectors in a group and persist their results together."""
        vector_ids = sorted(int(row["idx_vector"]) for row in member_metadata)
        analysis_columns = [self.vectorized_key, self.prediction_key]
        if self.target_key is not None:
            analysis_columns.append(self.target_key)
        members = (
            analysis_table.where(analysis_table.idx_vector.isin(vector_ids))
            .select(
                analysis_table.idx_vector,
                *[
                    get_expr_from_column_name(analysis_table, col)
                    for col in analysis_columns
                ],
            )
            .order_by(analysis_table.idx_vector)
            .collect()
        )
        if [int(row["idx_vector"]) for row in members] != vector_ids:
            raise ValueError(
                "Stored analysis group membership changed during processing."
            )

        vectors = torch.as_tensor(
            np.stack([row[self.vectorized_key] for row in members])
        )
        preds = torch.as_tensor(np.stack([row[self.prediction_key] for row in members]))
        if (
            isinstance(self.analysis_tool, GoldTorchPredictionAnalysisTool)
            and self.analysis_tool.mode == "loss"
        ):
            preds = preds.reshape(len(members), -1)
            if preds.shape[1] != 1:
                raise ValueError("loss predictions must contain one scalar per vector.")
            preds = preds[:, 0]
        target = None
        if self.target_key is not None:
            target = torch.as_tensor(
                np.stack([row[self.target_key] for row in members])
            )
            if target.ndim == 2 and target.shape[1] == 1:
                target = target.squeeze(1)

        result = self.analysis_tool.analyse(vectors, preds, target)
        self._validate_result(result, len(members))
        group_details = {
            "scope_id": key[0],
            "label": key[1],
            "cluster_idx": key[2],
            "analysis_tool": self._analysis_tool_id(),
        }
        summary = {
            **group_details,
            "cluster_score": result.cluster_score,
            "n_vectors": len(members),
            "n_samples": len({int(row["idx"]) for row in member_metadata}),
            "details": result.details | group_details,
        }
        analysis_table.batch_update(
            [
                {
                    "idx_vector": idx,
                    self.analysis_key: {**summary, "vector_score": float(score)},
                }
                for idx, score in zip(
                    vector_ids, result.vector_scores.tolist(), strict=True
                )
            ]
        )

    def _analysis_tool_id(self) -> dict[str, str | None]:
        """Identify the tool class and mode stored alongside completed results."""
        tool_type = type(self.analysis_tool)
        return {
            "class": f"{tool_type.__module__}.{tool_type.__qualname__}",
            "mode": getattr(self.analysis_tool, "mode", None),
        }

    def _label(self, row: dict[str, Any]) -> str | None:
        if self.label_key is None:
            return None
        value = row.get(self.label_key)
        derived = None
        if self.target_to_label is not None and self.target_key is not None:
            target = tuple(
                np.asarray(row[self.target_key]).reshape(-1).astype(int).tolist()
            )
            derived = self.target_to_label.get(target)
        if value is not None and derived is not None and value != derived:
            raise ValueError("explicit label conflicts with target_to_label mapping.")
        if value is None:
            value = derived
        if value is not None and not isinstance(value, str):
            raise ValueError("label values must be strings.")
        return value

    def _group_key(
        self, row: dict[str, Any]
    ) -> tuple[int | None, str | None, int | None]:
        scope = (
            None
            if self.scope_key is None
            else self._index_value(row[self.scope_key], "scope")
        )
        label = None if self.label_key is None else row.get(self.label_key)
        if label is not None and not isinstance(label, str):
            raise ValueError("label values must be strings.")
        if self.cluster_key is None:
            cluster = None
        else:
            if row.get(self.cluster_key) is None:
                raise ValueError("Configured cluster values cannot be null.")
            cluster = self._index_value(row[self.cluster_key], "cluster")
        return scope, label, cluster

    @staticmethod
    def _validate_result(result: PredictionAnalysis, expected: int) -> None:
        if (
            not isinstance(result, PredictionAnalysis)
            or not isinstance(result.vector_scores, torch.Tensor)
            or result.vector_scores.shape != (expected,)
            or not isinstance(result.details, dict)
        ):
            raise ValueError(
                "analysis tool must return one vector score per input row."
            )
        if not torch.isfinite(result.vector_scores).all() or not math.isfinite(
            result.cluster_score
        ):
            raise ValueError("analysis tool scores must be finite.")
        try:
            json.dumps(result.details, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "analysis tool details must be JSON-safe and finite."
            ) from exc

    @staticmethod
    def get_cluster_analysis(
        analysed: Table,
        cluster_idx: int | None = None,
        idx_key: Literal["idx", "idx_vector"] = "idx_vector",
        analysis_key: str = "analysis",
        scope_id: int | None = None,
        label: str | None = None,
        aggregation: Literal["mean", "max"] = "max",
        sort_by: Literal["score", "variance"] = "score",
    ) -> dict[tuple[int | None, str | None, int | None], ClusterAnalysis]:
        """Retrieve completed group analyses and member scores by vector or sample ID.

        Args:
            analysed: The PixelTable containing prediction analysis results.
            cluster_idx: Optional cluster index to retrieve across matching scopes and labels.
            idx_key: Index column used to identify members. Defaults to `"idx_vector"`.
                Use `"idx"` to aggregate multiple vectors per sample within each group.
            analysis_key: Column name for JSON analysis results. Defaults to `"analysis"`.
            scope_id: Optional clustering fit ID to retrieve.
            label: Optional label to retrieve.
            aggregation: Sample score reduction within a group, either `"mean"` or
                `"max"`. Defaults to `"max"`. Applies when `idx_key` is `"idx"`.
            sort_by: Sort groups by descending `"score"` or `"variance"`. Defaults to
                `"score"`. Groups without a variance value use zero for sorting.

        Returns:
            A dictionary keyed by `(scope_id, label, cluster_idx)`. Each value
            contains a group summary and member scores ordered from highest to
            lowest, with ties ordered by member ID. Returns an empty dictionary
            when no completed groups match.

        Raises:
            ValueError: If the index key, aggregation, or sort order is unsupported,
                or a stored analysis group is only partially complete.
        """
        if idx_key not in ("idx", "idx_vector"):
            raise ValueError("idx_key must be 'idx' or 'idx_vector'.")
        if aggregation not in ("mean", "max") or sort_by not in ("score", "variance"):
            raise ValueError("Invalid aggregation or sort_by value.")
        groups: dict[
            tuple[int | None, str | None, int | None],
            list[tuple[int, int, dict[str, Any]]],
        ] = defaultdict(list)
        analysis_col = get_expr_from_column_name(analysed, analysis_key)
        rows = (
            analysed.where(analysis_col != None)  # noqa: E711
            .select(analysed.idx, analysed.idx_vector, analysis_col)
            .collect()
        )
        for row in rows:
            raw = row[analysis_key]
            payload = json.loads(raw) if isinstance(raw, str) else raw
            key = (
                payload.get("scope_id"),
                payload.get("label"),
                payload.get("cluster_idx"),
            )
            if (
                cluster_idx is not None
                and key[2] != cluster_idx
                or scope_id is not None
                and key[0] != scope_id
                or label is not None
                and key[1] != label
            ):
                continue
            groups[key].append((int(row["idx"]), int(row["idx_vector"]), payload))
        result = {}
        for key, items in groups.items():
            payload = items[0][2]
            sample_count = len({idx for idx, _, _ in items})
            if len(items) != payload.get(
                "n_vectors", len(items)
            ) or sample_count != payload.get("n_samples", sample_count):
                raise ValueError("An analysis group is only partially complete.")
            if idx_key == "idx_vector":
                ranked = {vec: float(data["vector_score"]) for _, vec, data in items}
            else:
                by_sample: dict[int, list[float]] = defaultdict(list)
                for idx, _, data in items:
                    by_sample[idx].append(float(data["vector_score"]))
                reducer = np.mean if aggregation == "mean" else np.max
                ranked = {
                    idx: float(reducer(scores)) for idx, scores in by_sample.items()
                }
            ranked = dict(sorted(ranked.items(), key=lambda pair: (-pair[1], pair[0])))
            result[key] = ClusterAnalysis(
                key[0],
                key[1],
                key[2],
                len(items),
                sample_count,
                float(payload["cluster_score"]),
                payload["details"],
                ranked,
            )
        if sort_by == "variance":
            return dict(
                sorted(
                    result.items(),
                    key=lambda pair: (
                        -float(pair[1].details.get("variance", 0)),
                        str(pair[0]),
                    ),
                )
            )
        return dict(
            sorted(
                result.items(), key=lambda pair: (-pair[1].cluster_score, str(pair[0]))
            )
        )
