"""Analyze prediction severity within semantic data clusters.

The tensor tools compute per-vector severity and cluster summaries. The analyzer
stages vectors, predictions, targets, and grouping metadata in PixelTable before
writing resumable group results.

- `GoldPredictionAnalysisTool` defines the tensor-facing analysis contract.
- `GoldTorchPredictionAnalysisTool` computes loss or probability-based severity.
- `GoldPredictionAnalyzer` groups staged rows and persists cluster analysis.
- `PredictionAnalysis` and `ClusterAnalysis` describe tool and retrieval results.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
import pixeltable as pxt
import torch
from pixeltable import Error
from pixeltable.catalog import Table
from pixeltable.type_system import ArrayType
from torch.utils.data import DataLoader, Dataset

from goldener.do import GoldDoerWithTable
from goldener.pxt_utils import GoldPxtTorchDataset, get_valid_table
from goldener.utils import validate_batched_tensor, validate_scalar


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
        cluster_idx: Optional cluster ID; None when cluster grouping is disabled.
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
        """Analyze vectors, predictions, and optional targets."""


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
        """Return one higher-is-worse score per row and group statistics.

        Args:
            x: Finite floating tensor shaped `(num_vectors, feature_dim)`.
            preds: Finite scalar losses shaped `(num_vectors,)` or class
                probabilities shaped `(num_vectors, num_classes)`.
            target: Optional integer class indices shaped `(num_vectors,)` or
                one-hot values with the same shape as probability predictions.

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
    """Persist prediction severity grouped by semantic cluster and optional label.

    Inputs have one vector, prediction, and optional target per row. Table inputs
    need unique `idx_vector` and sample `idx`; dataset inputs retain provided IDs
    or use row positions. Inputs are staged in a local PixelTable table before any
    group is scored. Results are stored as JSON per vector, keyed by `idx_vector`;
    complete groups are reused after interruption. Dataset results are returned as
    `GoldPxtTorchDataset`. Scores weight vector rows equally by default. A custom
    analysis tool must preserve row correspondence and return JSON-safe details.
    Dataset `bfloat16` values are stored as `float32`; probability rows that differ
    from unit mass by at most `0.008` are renormalized to compensate for that cast.
    `idx` identifies the sample and `idx_vector` uniquely identifies each vector.
    Table input requires both IDs; Dataset input preserves integer IDs when supplied
    and otherwise uses row positions. `max_batches` caps whole groups after complete
    staging. `chunk` pages Table input, while `min_pxt_insert_size` bounds insert
    buffers. Completed groups are reused only when their staged rows and built-in
    tool identity match.

    Attributes:
        analysis_tool: Tensor analysis tool. Defaults to loss severity.
        vectorized_key: Input vector column.
        prediction_key: Input prediction/loss column.
        target_key: Optional target column.
        cluster_key: Optional cluster column; None pools rows by scope and label.
        analysis_key: JSON output column.
        scope_key: Optional integer column identifying a separate clustering fit.
        target_to_label: Optional mapping from target tuples to string labels.
        exclude_labels: Labels omitted before grouping.
        distribute: Distributed processing is unsupported.
        allow_existing: Whether the destination table can be resumed.
        drop_table: Whether to drop the table after creating a dataset snapshot.
        max_batches: Maximum number of whole groups scored in one call; zero stages inputs only.
        batch_size: Dataset ingestion batch size.
        num_workers: Number of DataLoader workers.
        chunk: Maximum Table page size; it does not subdivide analysis groups.
        collate_fn: Dataset collation function; defaults to Goldener's sequence-preserving collator.
        to_keep_schema: Additional source columns retained in the result table.
        min_pxt_insert_size: Minimum buffered rows per PixelTable insert.
        label_key: Optional string label column used as a group dimension.
        chunk: Optional I/O buffering setting; it does not subdivide analysis groups.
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
        """Configure persisted prediction analysis.

        Args:
            table_path: Local PixelTable destination.
            cluster_key: Integer cluster column, or None to pool by label and scope.
            vectorized_key: 1D floating vector column.
            prediction_key: Scalar loss or probability column.
            analysis_key: JSON output column.
            label_key: Optional string label used to split groups.
            target_to_label: Optional target tuple to string mapping. Requires both
                `label_key` and `target_key`.
            exclude_labels: Labels excluded before group analysis.
            to_keep_schema: Additional source columns retained in the table.
            min_pxt_insert_size: Minimum source rows accumulated for inserts.
            chunk: Optional I/O buffering setting.
            collate_fn: Dataset collation function; defaults to Goldener's sequence-preserving collator.
            batch_size: Dataset ingestion batch size.
            num_workers: DataLoader worker count.
            allow_existing: Whether to reuse an existing destination table.
            distribute: Distributed processing flag; True is unsupported.
            max_batches: Maximum whole groups analyzed in one call; zero only stages inputs.
            analysis_tool: Tensor analysis implementation; defaults to scalar loss severity.
            target_key: Optional numeric class target column.
            scope_key: Optional integer identifier for independently fitted cluster sets.
            drop_table: Whether to drop the result table after creating a dataset snapshot.

        Raises:
            ValueError: If grouping or batching options are invalid.
            NotImplementedError: If distributed processing is requested.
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
        self.analysis_tool = analysis_tool or GoldTorchPredictionAnalysisTool()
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
            table_path,
            allow_existing,
            drop_table,
            max_batches,
            collate_fn,
            to_keep_schema,
            min_pxt_insert_size,
            batch_size,
            num_workers,
            label_key,
        )

    @property
    def distribute(self) -> bool:
        return self._distribute

    @distribute.setter
    def distribute(self, value: bool) -> None:
        if value:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldPredictionAnalyzer."
            )
        self._distribute = False

    def _analysis_tool_id(self) -> dict[str, str | None]:
        tool_type = type(self.analysis_tool)
        return {
            "class": f"{tool_type.__module__}.{tool_type.__qualname__}",
            "mode": getattr(self.analysis_tool, "mode", None),
        }

    def analyze_in_table(self, to_analyse: Dataset | Table) -> Table:
        """Stage inputs and persist one JSON analysis payload per vector.

        Args:
            to_analyse: Dataset or table with one vector and prediction per row.

        Returns:
            The local result table. Groups left pending by `max_batches` retain null
            analysis values and are processed on a later call.

        Raises:
            ValueError: If inputs, group keys, or resumed snapshot contents are invalid.
        """
        table = self._setup_table(to_analyse)
        metadata_columns = ["idx_vector", "idx", self.analysis_key]
        metadata_columns.extend(
            key
            for key in (self.cluster_key, self.label_key, self.scope_key)
            if key is not None
        )
        metadata = table.select(
            *[getattr(table, key) for key in dict.fromkeys(metadata_columns)]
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

        completed = 0
        for key, member_metadata in sorted(
            pending_groups, key=lambda item: str(item[0])
        ):
            if self.max_batches is not None and completed >= self.max_batches:
                break
            vector_ids = sorted(int(row["idx_vector"]) for row in member_metadata)
            analysis_columns = [self.vectorized_key, self.prediction_key]
            if self.target_key is not None:
                analysis_columns.append(self.target_key)
            member_rows = (
                table.where(table.idx_vector.isin(vector_ids))
                .select(
                    table.idx_vector,
                    *[getattr(table, column) for column in analysis_columns],
                )
                .order_by(table.idx_vector)
                .collect()
            )
            member_rows_by_id = {int(row["idx_vector"]): row for row in member_rows}
            if set(member_rows_by_id) != set(vector_ids):
                raise ValueError(
                    "Stored analysis group membership changed during processing."
                )
            members = [member_rows_by_id[idx] for idx in vector_ids]
            vectors = torch.as_tensor(
                np.stack([row[self.vectorized_key] for row in members])
            )
            preds = torch.as_tensor(
                np.stack([row[self.prediction_key] for row in members])
            )
            if (
                isinstance(self.analysis_tool, GoldTorchPredictionAnalysisTool)
                and self.analysis_tool.mode == "loss"
            ):
                preds = preds.reshape(len(members), -1)
                if preds.shape[1] != 1:
                    raise ValueError(
                        "loss predictions must contain one scalar per vector."
                    )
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
            details = dict(result.details)
            details.update(
                {
                    "scope_id": key[0],
                    "label": key[1],
                    "cluster_idx": key[2],
                    "analysis_tool": self._analysis_tool_id(),
                }
            )
            sample_count = len({int(row["idx"]) for row in member_metadata})
            payloads = []
            for row, score in zip(members, result.vector_scores.tolist()):
                payload = {
                    "scope_id": key[0],
                    "label": key[1],
                    "cluster_idx": key[2],
                    "cluster_score": result.cluster_score,
                    "vector_score": float(score),
                    "n_vectors": len(members),
                    "n_samples": sample_count,
                    "analysis_tool": self._analysis_tool_id(),
                    "details": details,
                }
                payloads.append(
                    {"idx_vector": int(row["idx_vector"]), self.analysis_key: payload}
                )
            table.batch_update(payloads)
            completed += 1
        return table

    def analyze_in_dataset(self, to_analyse: Dataset | Table) -> GoldPxtTorchDataset:
        """Analyze inputs and return a dataset snapshot of the result table."""
        table = self.analyze_in_table(to_analyse)
        dataset = GoldPxtTorchDataset(table, keep_cache=True)
        if self.drop_table:
            pxt.drop_table(self.table_path)
        return dataset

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
            else self._integer_value(row[self.scope_key], "scope")
        )
        label = None if self.label_key is None else row.get(self.label_key)
        if label is not None and not isinstance(label, str):
            raise ValueError("label values must be strings.")
        if self.cluster_key is None:
            cluster = None
        else:
            if row.get(self.cluster_key) is None:
                raise ValueError("Configured cluster values cannot be null.")
            cluster = self._integer_value(row[self.cluster_key], "cluster")
        return scope, label, cluster

    @staticmethod
    def _integer_value(value: Any, name: str) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(f"{name} values must be integers.")
        return int(value)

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

    def _setup_table(self, source: Dataset | Table) -> Table:
        try:
            existing = pxt.get_table(self.table_path, if_not_exists="ignore")
        except Error:
            existing = None
        if existing is not None and not self.allow_existing:
            raise ValueError(
                f"Table at path {self.table_path} already exists and allow_existing is False."
            )
        schema: dict[str, Any] = dict(self._MINIMAL_SCHEMA)
        iterator = None
        first_batch = None
        if isinstance(source, Table):
            source_schema = source.select().schema
            if self.vectorized_key in source_schema:
                if not isinstance(source_schema[self.vectorized_key], ArrayType):
                    raise ValueError("vectorized_key must contain array vectors.")
                schema[self.vectorized_key] = source_schema[self.vectorized_key]
            if self.prediction_key in source_schema:
                schema[self.prediction_key] = source_schema[self.prediction_key]
            if self.target_key is not None and self.target_key in source_schema:
                schema[self.target_key] = source_schema[self.target_key]
        else:
            loader = DataLoader(
                source,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
            )
            iterator = iter(loader)
            first_batch = next(iterator, None)
            if first_batch is not None:
                self._validate_dataset_batch(first_batch)
                vectors = torch.as_tensor(first_batch[self.vectorized_key])
                schema[self.vectorized_key] = self._array_schema(vectors[0])
                predictions = torch.as_tensor(first_batch[self.prediction_key])
                schema[self.prediction_key] = self._value_schema(predictions[0])
                if self.target_key is not None:
                    targets = torch.as_tensor(first_batch[self.target_key])
                    schema[self.target_key] = self._value_schema(targets[0])
            else:
                schema[self.vectorized_key] = ArrayType((1,), np.dtype("float32"))
                schema[self.prediction_key] = pxt.Float
        schema.setdefault(self.vectorized_key, ArrayType((1,), np.dtype("float32")))
        schema.setdefault(self.prediction_key, pxt.Float)
        schema[self.analysis_key] = pxt.Json
        if self.cluster_key is not None:
            schema[self.cluster_key] = pxt.Int
        if self.label_key is not None:
            schema[self.label_key] = pxt.String
        if self.target_key is not None:
            schema.setdefault(self.target_key, pxt.Int)
        if self.scope_key is not None:
            schema[self.scope_key] = pxt.Int
        if self.to_keep_schema:
            schema.update(self.to_keep_schema)
        table = get_valid_table(
            existing if existing is not None else self.table_path, schema, "idx_vector"
        )
        if isinstance(source, Table):
            required = [self.vectorized_key, self.prediction_key, "idx", "idx_vector"]
            if self.cluster_key is not None:
                required.append(self.cluster_key)
            if self.label_key is not None and self.target_to_label is None:
                required.append(self.label_key)
            elif self.label_key is not None and self.label_key in source.columns():
                required.append(self.label_key)
            if self.target_key is not None:
                required.append(self.target_key)
            if self.scope_key is not None:
                required.append(self.scope_key)
            required.extend(self.to_keep_schema or {})
            missing = set(required) - set(source.columns())
            if missing:
                raise ValueError(
                    f"Source table is missing required columns: {missing}."
                )
        existing_ids = {
            int(row["idx_vector"]) for row in table.select(table.idx_vector).collect()
        }
        has_completed = bool(
            table.where(table[self.analysis_key] != None)  # noqa: E711
            .select(table.idx_vector)
            .limit(1)
            .collect()  # noqa: E711
        )
        if has_completed:
            completed_payloads = (
                table.where(table[self.analysis_key] != None)  # noqa: E711
                .select(table[self.analysis_key])
                .collect()
            )
            if any(
                row[self.analysis_key].get("analysis_tool") != self._analysis_tool_id()
                for row in completed_payloads
            ):
                raise ValueError(
                    "The analysis tool configuration changed; use a new table."
                )
        seen_ids: set[int] = set()
        insert_buffer: list[dict[str, Any]] = []
        insert_size = self.min_pxt_insert_size

        def process_rows(raw_rows: list[dict[str, Any]], position: int) -> None:
            normalized = []
            for offset, row in enumerate(raw_rows):
                stored = self._normalized_row(row, position + offset)
                if stored is None:
                    continue
                if (
                    self.label_key is not None
                    and stored[self.label_key] in self.exclude_labels
                ):
                    continue
                normalized.append(stored)
            if not normalized:
                return
            page_ids = [int(row["idx_vector"]) for row in normalized]
            if len(page_ids) != len(set(page_ids)) or seen_ids.intersection(page_ids):
                raise ValueError("idx_vector values must be unique.")
            seen_ids.update(page_ids)
            old_rows = table.where(table.idx_vector.isin(page_ids)).select().collect()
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
                table.insert(insert_buffer[:insert_size])
                del insert_buffer[:insert_size]

        page_size = self.chunk or self.min_pxt_insert_size
        if isinstance(source, Table):
            columns = list(dict.fromkeys(required))
            query = source.select(*[getattr(source, key) for key in columns]).order_by(
                source.idx_vector
            )
            position = 0
            while True:
                page = query.limit(page_size, offset=position).collect()
                if not page:
                    break
                process_rows(list(page), position)
                position += len(page)
        else:
            position = 0
            if first_batch is not None:
                self._process_dataset_batch(first_batch, position, process_rows)
                position += len(torch.as_tensor(first_batch[self.vectorized_key]))
            if iterator is not None:
                for batch in iterator:
                    self._process_dataset_batch(batch, position, process_rows)
                    position += len(torch.as_tensor(batch[self.vectorized_key]))
        if insert_buffer:
            table.insert(insert_buffer)
        if existing_ids - seen_ids:
            raise ValueError(
                "Resumed analysis inputs must match the staged snapshot membership."
            )
        if has_completed and seen_ids != existing_ids:
            raise ValueError(
                "Resumed analysis inputs must match the analyzed snapshot membership."
            )
        return table

    def _process_dataset_batch(
        self, batch: dict[str, Any], position: int, process_rows: Callable[..., None]
    ) -> None:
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
        process_rows(raw_rows, position)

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
        vectors = torch.as_tensor(batch[self.vectorized_key])
        predictions = torch.as_tensor(batch[self.prediction_key])
        validate_batched_tensor(
            vectors, 2, None, self.__class__.__name__, kind="floating"
        )
        if predictions.ndim == 0 or predictions.shape[0] != vectors.shape[0]:
            raise ValueError("predictions must align with vectors.")
        required = [self.cluster_key] if self.cluster_key is not None else []
        if self.target_key is not None:
            required.append(self.target_key)
        if self.scope_key is not None:
            required.append(self.scope_key)
        if self.label_key is not None and self.target_to_label is None:
            required.append(self.label_key)
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(
                f"Dataset is missing grouping or target columns: {missing}."
            )
        for key in (self.cluster_key, self.label_key, self.target_key, self.scope_key):
            if key is not None and key in batch and len(batch[key]) != len(vectors):
                raise ValueError(f"{key} values must align with vectors.")

    @staticmethod
    def _storage_tensor(value: Any) -> np.ndarray | np.generic | Any:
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

    def _normalized_row(
        self, row: dict[str, Any], position: int
    ) -> dict[str, Any] | None:
        vector = np.asarray(row[self.vectorized_key])
        pred = np.asarray(row[self.prediction_key])
        if (
            vector.ndim != 1
            or not np.issubdtype(vector.dtype, np.floating)
            or not np.isfinite(vector).all()
        ):
            raise ValueError("each vector must be a finite floating 1D array.")
        if not np.isfinite(pred).all():
            raise ValueError("predictions must contain only finite values.")
        if not np.issubdtype(pred.dtype, np.floating):
            raise ValueError("predictions must contain floating values.")
        idx_vector = self._index_value(row.get("idx_vector", position), "idx_vector")
        idx = self._index_value(row.get("idx", idx_vector), "idx")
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
        if self.target_key is not None:
            target_value = normalized[self.target_key]
            if isinstance(target_value, np.ndarray) and target_value.ndim == 0:
                normalized[self.target_key] = target_value.item()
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
        """Retrieve complete grouped analyses, optionally filtered by identity."""
        if idx_key not in ("idx", "idx_vector"):
            raise ValueError("idx_key must be 'idx' or 'idx_vector'.")
        if aggregation not in ("mean", "max") or sort_by not in ("score", "variance"):
            raise ValueError("Invalid aggregation or sort_by value.")
        groups: dict[
            tuple[int | None, str | None, int | None],
            list[tuple[int, int, dict[str, Any]]],
        ] = defaultdict(list)
        rows = analysed.select(
            analysed.idx, analysed.idx_vector, getattr(analysed, analysis_key)
        ).collect()
        for row in rows:
            raw = row.get(analysis_key)
            if raw is None:
                continue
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
