"""Stage input vectors for persisted operations.

- `_VectorTableDoer` extends `goldener.do.GoldDoerWithTable` with shared
  ingestion and restart handling for operations with one result per vector.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import pixeltable as pxt
from pixeltable.catalog import Table
from pixeltable.type_system import ArrayType
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from goldener.do import GoldDoerWithTable
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    check_pxt_table_has_primary_key,
    get_expr_from_column_name,
    get_valid_table,
    make_batch_ready_for_table,
    validate_vector_column,
)
from goldener.utils import get_indices_with_labels, validate_batched_tensor


@dataclass
class _Columns:
    """Columns needed for a run and the subset copied into the destination."""

    result: str
    required: list[str]
    metadata: dict[str, type]
    retained: dict[str, type]


class _VectorTableDoer(GoldDoerWithTable):
    """Stage rows keyed by vector ID before computing results.

    Dataset inputs always persist their vectors. Table inputs can supply vectors
    directly during computation. Resuming fills missing retained inputs without
    replacing previously staged values or results.

    Attributes:
        vectorized_key: Column containing a vector per row.
        include_vectorized_in_table: Whether to copy vectors from Table inputs.
    """

    _COPY_TABLE_RESULT = True
    _ALLOW_SINGLETON_VECTOR_AXIS = False
    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }
    vectorized_key: str
    include_vectorized_in_table: bool

    def _open_vector_table(
        self, result_key: str, result_type: type, metadata: dict[str, type]
    ) -> Table:
        try:
            existing = pxt.get_table(self.table_path, if_not_exists="ignore")
        except pxt.Error:
            existing = None
        if existing is not None:
            check_pxt_table_has_primary_key(existing, {"idx_vector"})
            if not self.allow_existing:
                raise ValueError(
                    f"Table at path {self.table_path} already exists while allow_existing is False."
                )
        table = get_valid_table(
            existing if existing is not None else self.table_path,
            self._MINIMAL_SCHEMA | metadata | (self.to_keep_schema or {}),
            primary_key="idx_vector",
        )
        if result_key not in table.columns():
            table.add_columns({result_key: result_type})
        return table

    def _validate_extra_inputs(self, batch: dict[str, Any]) -> None:
        """Validate any operation-specific inputs alongside the vectors."""

    def _setup_vector_table(
        self,
        source: Dataset | Table,
        result_key: str,
        result_type: type,
        *,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
        exclude_labels: set[str] | None = None,
        extra_inputs: dict[str, type] | None = None,
        cluster_key: str | None = None,
        table_batch_size: int | None = None,
    ) -> Table:
        """Prepare the destination and project Table inputs for the shared batch loop."""
        metadata: dict[str, type] = {}
        if self.label_key is not None:
            metadata[self.label_key] = pxt.String
        if cluster_key is not None:
            metadata[cluster_key] = pxt.Int
        table = self._open_vector_table(result_key, result_type, metadata)
        stored = {row["idx_vector"] for row in table.select(table.idx_vector).collect()}
        inputs = {self.vectorized_key: pxt.Float, **(extra_inputs or {})}
        kept = self.to_keep_schema or {}
        retained = {
            key: dtype
            for key, dtype in inputs.items()
            if not isinstance(source, Table)
            or self.include_vectorized_in_table
            or key in kept
        }
        fields = _Columns(
            result_key, list(dict.fromkeys([*inputs, *kept])), metadata, retained
        )
        missing = self._missing_inputs(table, stored, retained) if stored else {}
        batch_size = self.batch_size
        if isinstance(source, Table):
            dataset = self._table_dataset(
                source,
                table,
                fields,
                stored,
                missing,
                restriction_idx_key if restrict_to is not None else None,
            )
            if dataset is None:
                return table
            source = dataset
            batch_size = table_batch_size or batch_size
        elif fields.retained.keys() <= set(table.columns()):
            self._validate_stored_inputs(table, fields)

        loader = DataLoader(
            source,
            batch_size=batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )
        self._stage_vector_batches(
            loader,
            table,
            fields,
            stored,
            missing,
            restrict_to,
            restriction_idx_key,
            exclude_labels,
        )
        return table

    @staticmethod
    def _missing_inputs(
        table: Table, stored: set[int], retained: dict[str, type]
    ) -> dict[int, list[str]]:
        """Identify individual fields to repair without overwriting existing values."""
        schema = table.select().schema
        missing: dict[int, list[str]] = defaultdict(list)
        for key in retained:
            if key not in schema:
                for idx in stored:
                    missing[idx].append(key)
            else:
                column = get_expr_from_column_name(table, key)
                for row in (
                    table.where(column == None).select(table.idx_vector).collect()  # noqa: E711
                ):
                    missing[row["idx_vector"]].append(key)

        return missing

    def _validate_stored_inputs(self, table: Table, fields: _Columns) -> None:
        schema = table.select().schema
        for key in fields.retained:
            if key == self.vectorized_key or isinstance(schema[key], ArrayType):
                validate_vector_column(table, key)

    def _table_dataset(
        self,
        source: Table,
        table: Table,
        fields: _Columns,
        stored: set[int],
        missing: dict[int, list[str]],
        restriction_idx_key: str | None,
    ) -> GoldPxtTorchDataset | None:
        """Project the source once, skipping materialization for completed tables."""
        columns = source.columns()
        required = [*fields.required, "idx", "idx_vector"]
        if restriction_idx_key is not None:
            required.append(restriction_idx_key)
        for key in required:
            if key not in columns:
                raise ValueError(
                    f"Source table does not contain the required column {key}."
                )
        source_schema = source.select().schema
        for key in fields.retained:
            if key not in table.columns():
                table.add_columns({key: source_schema[key].copy(nullable=True)})  # type: ignore[dict-item]
        self._validate_stored_inputs(table, fields)
        if (
            stored
            and not missing
            and all(
                row["idx_vector"] in stored
                for row in source.select(source.idx_vector).collect()
            )
        ):
            return None
        if not source.count() and not missing:
            return None
        optional = list(fields.metadata)
        if self._COPY_TABLE_RESULT:
            optional.append(fields.result)
        projection = dict.fromkeys(
            required + [key for key in optional if key in columns]
        )
        return GoldPxtTorchDataset(
            source.select(
                *[get_expr_from_column_name(source, key) for key in projection]
            ),
            keep_cache=False,
        )

    def _stage_vector_batches(
        self,
        loader: DataLoader,
        table: Table,
        fields: _Columns,
        stored: set[int],
        missing: dict[int, list[str]],
        restrict_to: set[int] | None,
        restriction_idx_key: str,
        exclude_labels: set[str] | None,
    ) -> None:
        """Infer stored shapes, repair null inputs and insert new rows in one pass."""
        schema = table.select().schema
        infer = fields.retained.keys() - schema.keys()
        if self.max_batches == 0 and not infer and not missing:
            return

        next_idx = 0
        pending: list[dict[str, Any]] = []
        for batch_idx, batch in enumerate(
            tqdm(loader, desc=f"Staging rows for {self.table_path}")
        ):
            if not isinstance(batch, dict):
                raise ValueError(
                    "Sample must be a dictionary after applying the collate_fn."
                )
            for key in fields.required:
                if key not in batch:
                    raise ValueError(
                        f"Source dataset does not contain the required column {key}."
                    )
            vectors = batch[self.vectorized_key]
            if (
                self._ALLOW_SINGLETON_VECTOR_AXIS
                and self.vectorized_key not in fields.retained
                and isinstance(vectors, torch.Tensor)
                and vectors.ndim == 3
            ):
                vectors = vectors.squeeze(1)
            validate_batched_tensor(
                vectors, 2, None, self.vectorized_key, kind="floating"
            )
            self._validate_extra_inputs(batch)
            if infer:
                for key in infer:
                    dtype = fields.retained[key]
                    shape = tuple(batch[key].shape[1:])
                    column = pxt.Array[shape, dtype] if shape else dtype  # type: ignore[misc]
                    table.add_columns({key: column})
                schema = table.select().schema
                self._validate_stored_inputs(table, fields)
                infer.clear()

            size = len(vectors)
            if "idx_vector" not in batch:
                batch["idx_vector"] = list(range(next_idx, next_idx + size))
            next_idx += size
            batch.setdefault("idx", batch["idx_vector"])
            for key in ("idx", "idx_vector"):
                validate_batched_tensor(
                    torch.as_tensor(batch[key]), 1, size, key, kind="integer"
                )
            batch.setdefault(fields.result, [None] * size)
            keys = [
                "idx",
                fields.result,
                *(self.to_keep_schema or {}),
                *fields.retained,
            ]
            keys.extend(key for key in fields.metadata if key in batch)
            keys = list(dict.fromkeys(keys))
            for key in keys:
                value = batch[key]
                if isinstance(value, torch.Tensor) and isinstance(
                    schema[key], ArrayType
                ):
                    if value.dtype == torch.bfloat16:
                        value = value.float()
                    batch[key] = value.detach().cpu().numpy()

            if (
                exclude_labels is not None
                and self.label_key is not None
                and self.label_key in batch
            ):
                stored.update(
                    get_indices_with_labels(
                        batch, self.label_key, exclude_labels, index_key="idx_vector"
                    )
                )
            updates: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
            rows = make_batch_ready_for_table(batch, keys, "idx_vector")
            for position, row in enumerate(rows):
                idx = row["idx_vector"]
                if idx in missing:
                    missing_keys = tuple(missing.pop(idx))
                    updates[missing_keys].append(
                        {
                            "idx_vector": idx,
                            **{key: row[key] for key in missing_keys},
                        }
                    )
                if idx in stored or (
                    self.max_batches is not None and batch_idx >= self.max_batches
                ):
                    continue
                if (
                    restrict_to is not None
                    and int(batch[restriction_idx_key][position]) not in restrict_to
                ):
                    continue
                pending.append(row)
                stored.add(idx)
            for rows_to_fill in updates.values():
                table.batch_update(rows_to_fill)
            if len(pending) >= self.min_pxt_insert_size:
                table.insert(pending)
                pending = []
            if (
                self.max_batches is not None
                and batch_idx + 1 >= self.max_batches
                and not missing
            ):
                break
        if missing:
            raise ValueError(
                f"{len(missing)} rows in {self.table_path} have no sample in the source, so their inputs cannot be filled: {sorted(missing)[:10]}"
            )
        if infer:
            raise ValueError("Cannot infer vector shape from an empty dataset.")
        if pending:
            table.insert(pending)
