"""Coordinate dataset operations and restartable PixelTable storage.

Goldener calls each intermediary table a **gold table**. It stores completed
results locally in PixelTable so you can restart an interrupted computation.
Rerun the operation with the same inputs, settings, and table path to reuse
the results in the gold table and finish the remaining work.

- `GoldTool` provides optional memory profiling hooks for tensor computation tools.
- `GoldDoer` holds lifecycle options shared by composed and persisted operations.
- `GoldDoerWithTable` validates source batches, tracks identities and persists results.
- `GoldDoerFromSamples` handles model inputs and labels derived during vectorization.
- `GoldDoerFromVectors` stages existing vectors for downstream computation.
"""

import math
import time
from abc import abstractmethod, ABC
from collections import defaultdict
from dataclasses import asdict
from itertools import islice
from logging import getLogger
from typing import TYPE_CHECKING, Callable, Any

import pixeltable as pxt
import torch
from pixeltable import Table
from pixeltable.exprs import Expr
from pixeltable.type_system import ArrayType
from torch.utils.data import Dataset, DataLoader

from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    validate_vector_column,
    check_pxt_table_has_primary_key,
    get_valid_table,
    get_max_value_in_column,
    get_expr_from_column_name,
    make_batch_ready_for_table,
    count_computed_elements,
)

from goldener.torch_utils import (
    collate_keeping_sequences_as_sequences,
)
from goldener.utils import (
    validate_batched_tensor,
    filter_batch_from_indices,
    validate_scalar,
    ValidateBatchedTensorOptions,
)

if TYPE_CHECKING:
    from goldener.profile import GoldExtrapolator
    from goldener.vectorize import GoldTensorVectorizationTool

logger = getLogger(__name__)


class GoldTool(ABC):
    """Base class for Goldener tensor computation tools.

    Declares optional resource-profiling hooks consumed by `GoldMemoryEstimator` (and
    future profilers). Tool families that do not yet implement profiling inherit
    `NotImplementedError` defaults.
    """

    @property
    def memory_extrapolator(self) -> "GoldExtrapolator":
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


class GoldDoer(ABC):
    """Shared initialization for data-orchestration features.

    Supply a PixelTable table or a dataset whose `collate_fn` returns a dictionary.
    Required columns depend on the operation.

    Attributes:
        allow_existing: Whether to allow using existing tables. Defaults to True.
        drop_table: Whether to drop intermediate tables. Defaults to False.
        max_batches: Optional maximum number of batches to process.
            It should only be set for test purposes.
    """

    def __init__(
        self,
        allow_existing: bool = True,
        drop_table: bool = False,
        max_batches: int | None = None,
    ) -> None:
        """Initialize the GoldDoer.

        Args:
            allow_existing: Whether to allow using existing tables. Defaults to True.
            drop_table: Whether to drop intermediate tables. Defaults to False.
            max_batches: Optional maximum number of batches to process.
                It should only be set for test purposes.

        Raises:
            ValueError: If a specified batch limit is not a positive integer.
        """
        self.allow_existing = allow_existing
        self.drop_table = drop_table
        validate_scalar(
            max_batches,
            "max_batches",
            allow_none=True,
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        self.max_batches = max_batches


class GoldDoerWithTable(GoldDoer, ABC):
    """Shared initialization for data-orchestration features that populate intermediate tables.

    Each batch needs one nonnegative integer `idx` per row, unique for sample
    inputs. Include configured labels and retained columns unless generated
    by the operation. Table inputs are projected to the columns used by the
    stage before collation. Tensor dimensions must be positive and
    floating-point values finite.

    The column names of the table are validated at initialization.
    `_GOLD_INDEX_KEYS` reserves `idx` and `idx_vector` to identify samples and vectors.
    Those names are merged with the keys of `_MINIMAL_SOURCE_GOLD_SCHEMA`, and that merged set is what collision
    checks treat as identity columns. A customizable key cannot use a name in
    the merged set. Customizable keys also cannot share one value across two
    attributes. `to_keep_schema` cannot redefine a name in the merged set.
    Child classes must set their own attributes before calling
    `super().__init__()`.

    Attributes:
        table_path: Path to the PixelTable table where results are stored.
        result_key: Column containing the result per row.
        include_tensors_in_table: Whether to copy tensors from Table inputs.
            The columns to add are determined by `tensors_specification`.
        force_fixed_result_shape: Whether to infer a fixed array shape from the first result.
        allow_existing: Whether to allow using existing tables. Defaults to True.
        drop_table: Whether to drop intermediate tables. Defaults to False.
        max_batches: Optional maximum number of batches to process.
            It should only be set for test purposes.
        collate_fn: Function to collate dataset samples into batches. If None,
            `collate_keeping_sequences_as_sequences` is used.
        to_keep_schema: Optional schema for additional columns to preserve.
        min_pxt_insert_size: Minimum number of rows to accumulate before inserting
            into PixelTable. Defaults to 100.
        batch_size: Batch size used when iterating over the data. Defaults to 1.
        num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
        label_key: Optional key for label stratification.
        estimation_time_batch_count: Number of batches to estimate computation time.

    Note:
        Every source must supply all identity columns in `_MINIMAL_SOURCE_GOLD_SCHEMA`.
        The output schema can add generated identities. For example, expanding a
        sample into vectors adds `idx_vector` to the stored rows.
    """

    _GOLD_INDEX_KEYS: frozenset[str] = frozenset({"idx", "idx_vector"})
    _MINIMAL_SOURCE_GOLD_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
    }
    force_fixed_result_shape: bool = True
    _RESULT_TYPE: type = pxt.Float
    _COMPUTES_RESULT_DURING_STAGING = True
    _PRIMARY_INDEX_KEY: str = "idx"

    def __init__(
        self,
        table_path: str,
        result_key: str,
        include_tensors_in_table: bool = False,
        allow_existing: bool = True,
        drop_table: bool = False,
        max_batches: int | None = None,
        collate_fn: Callable | None = None,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        label_key: str | None = None,
        estimation_time_batch_count: int = 5,
    ) -> None:
        """Initialize the GoldDoerWithTable.

        Args:
            table_path: Path to the PixelTable table where results are stored.
            result_key: Column name for the result of the operation.
            include_tensors_in_table: Whether to copy tensors from Table inputs.
                The columns to add are determined by `tensors_specification`.
            allow_existing: Whether to allow using existing tables. Defaults to True.
            drop_table: Whether to drop intermediate tables. Defaults to False.
            max_batches: Optional maximum number of batches to process.
                It should only be set for test purposes.
            collate_fn: Function to collate dataset samples into batches. If None,
                `collate_keeping_sequences_as_sequences` is used.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Minimum number of rows to accumulate before inserting
                into PixelTable. Defaults to 100.
            batch_size: Batch size used when iterating over the data. Defaults to 1.
            num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
            label_key: Optional key for label stratification.
            estimation_time_batch_count: Number of batches to estimate computation time. Defaults to 5.

        Raises:
            ValueError: If a key attribute is named after an identity column, if key
                attributes share the same value, or if `to_keep_schema` defines an
                identity column, or if batch limits or insertion sizes are not positive
                integers or the worker count is negative.
        """
        super().__init__(
            allow_existing=allow_existing,
            drop_table=drop_table,
            max_batches=max_batches,
        )

        self.table_path = table_path
        self.include_tensors_in_table = include_tensors_in_table
        self.collate_fn = (
            collate_fn
            if collate_fn is not None
            else collate_keeping_sequences_as_sequences
        )
        self.to_keep_schema = to_keep_schema
        for name, value in (
            ("min_pxt_insert_size", min_pxt_insert_size),
            ("batch_size", batch_size),
            ("estimation_time_batch_count", estimation_time_batch_count),
        ):
            validate_scalar(
                value, name, kind="integer", require_nonnegative=True, allow_zero=False
            )
        validate_scalar(
            num_workers, "num_workers", kind="integer", require_nonnegative=True
        )
        self.min_pxt_insert_size = min_pxt_insert_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.label_key = label_key
        self.result_key = result_key
        self.estimation_time_batch_count = estimation_time_batch_count
        self._validate_column_names()

    @property
    @abstractmethod
    def tensors_specification(self) -> dict[str, ValidateBatchedTensorOptions]:
        """Return a dictionary mapping tensor keys with their tensor validation specification.

        Each key corresponds to a tensor in the input data, and the value
        is the validation specification for this tensor.
        If the value is None, the tensor can have any number of dimensions.
        """

    @property
    def required_source_keys(self) -> set[str]:
        """Return the set of keys required in the source dataset or table."""
        return set(self._get_minimal_source_schema_without_tensors()) | set(
            self.tensors_specification
        )

    @property
    def required_intermediary_keys(self) -> set[str]:
        """Return the set of keys required in the intermediary table."""
        intermediary_keys = set(
            self._get_minimal_source_schema_without_tensors()
        ) | set(self.minimal_gold_schema)
        if self.include_tensors_in_table:
            intermediary_keys |= set(self.tensors_specification)
        intermediary_keys.add(self.result_key)
        return intermediary_keys

    @property
    def primary_index_key(self) -> str:
        """Return the primary index key used in the intermediary table.

        This key is used to uniquely identify rows in the intermediary table.
        It can be customized by subclasses if needed.
        """
        return self._PRIMARY_INDEX_KEY

    @property
    def minimal_gold_schema(self) -> dict[str, type]:
        """Return the identity columns stored in the output table.

        It can be customized by subclasses if needed.
        """
        return self._MINIMAL_SOURCE_GOLD_SCHEMA

    @property
    def _key_attributes(self) -> dict[str, str]:
        """Return string attributes whose names contain `key`.

        `None` values are omitted. Non-string values are omitted.
        """
        return {
            name: value
            for name, value in vars(self).items()
            if "key" in name and isinstance(value, str)
        }

    @property
    def identity_column_names(self) -> set[str]:
        """column names reserved for Goldener actions"""
        return set(self._MINIMAL_SOURCE_GOLD_SCHEMA) | set(self._GOLD_INDEX_KEYS)

    @property
    def source_index_key(self) -> str:
        """the index used to identify rows in the source dataset or table"""
        return (
            "idx_vector" if "idx_vector" in self._MINIMAL_SOURCE_GOLD_SCHEMA else "idx"
        )

    def _validate_key_attributes(self) -> None:
        """Reject customizable keys that use a merged identity name.

        Raises:
            ValueError: If a customizable key equals a name in
                `_GOLD_INDEX_KEYS` merged with the keys of `_MINIMAL_SOURCE_GOLD_SCHEMA`.
        """
        identity_columns = self.identity_column_names
        for name, value in self._key_attributes.items():
            if value in identity_columns:
                raise ValueError(
                    f"{name}='{value}' collides with the identity column '{value}'."
                )

    def _validate_column_names(self) -> None:
        """Check merged identity names, duplicate keys, and kept columns.

        Customizable keys are checked by `_validate_key_attributes`. The
        identity set is the keys of `_MINIMAL_SOURCE_GOLD_SCHEMA` merged with
        `_GOLD_INDEX_KEYS`, so `idx` and `idx_vector` raise the identity-column
        error even when the schema lists only `idx`. If that check passes,
        duplicate customizable keys are reported together. `to_keep_schema`
        may share a name with an input key attribute (for example `label_key`
        and a kept label column). It cannot redefine a name in the merged set.

        Raises:
            ValueError: If a customizable key uses a merged identity name, if
                customizable keys share the same value (all duplicates are
                reported at once), or if `to_keep_schema` defines a merged
                identity name.
        """
        self._validate_key_attributes()
        key_attributes = self._key_attributes
        identity_columns = self.identity_column_names

        attributes_by_value: dict[str, list[str]] = defaultdict(list)
        for name, value in key_attributes.items():
            attributes_by_value[value].append(name)
        duplicates = [
            f"'{value}' ({', '.join(names)})"
            for value, names in attributes_by_value.items()
            if len(names) > 1
        ]
        if duplicates:
            raise ValueError(
                f"Key attributes share the same column name: {'; '.join(duplicates)}."
            )

        if self.to_keep_schema is not None:
            kept_columns = set(self.to_keep_schema)
            collisions = sorted(identity_columns & kept_columns)
            if collisions:
                raise ValueError(
                    f"to_keep_schema cannot redefine the identity columns {collisions}."
                )

    def _get_minimal_source_schema_without_tensors(self) -> dict[str, type]:
        """Return the minimal source schema without tensor columns.

        It includes the required identity columns and any additional columns specified in `to_keep_schema`.
        If `label_key` is specified, it is also included in the schema. It does not overwrite any existing
        keys in `to_keep_schema`.
        """
        schema = self._MINIMAL_SOURCE_GOLD_SCHEMA.copy()
        schema.update(self.to_keep_schema or {})
        if self.label_key is not None:
            # label type has been specified in to_keep_schema is kept
            schema.setdefault(self.label_key, pxt.String)
        return schema

    def _validate_batch_tensors(self, batch: dict[str, Any]) -> None:
        for key, validation_options in self.tensors_specification.items():
            validate_batched_tensor(
                torch.as_tensor(batch[key]),
                name=key,
                **asdict(validation_options),
            )

    def _source_keys(self, available: set[str]) -> set[str]:
        """Include preexisting results for stages that process pending rows later."""
        keys = self.required_source_keys
        if not self._COMPUTES_RESULT_DURING_STAGING and self.result_key in available:
            keys.add(self.result_key)
        return keys

    def _validate_source_keys(self, keys: set[str]) -> set[str]:
        requested = self._source_keys(keys)
        missing = requested - keys
        if missing:
            raise ValueError(
                f"Source does not contain the required column {min(missing)}."
            )
        return requested

    def _validate_batch(self, batch: dict[str, Any]) -> set[int]:
        """Validate all source IDs before applying restrictions or resume filters."""
        if not isinstance(batch, dict):
            raise ValueError(
                "Sample must be a dictionary after applying the collate_fn."
            )

        self._validate_source_keys(set(batch))

        # validate gold indices
        size = None
        for key in self._MINIMAL_SOURCE_GOLD_SCHEMA:
            ids = torch.as_tensor(batch[key])
            validate_batched_tensor(
                ids, 1, size, key, kind="integer", require_nonnegative=True
            )
            size = len(ids)

        indices = set(torch.as_tensor(batch[self.source_index_key]).tolist())
        if len(indices) != size:
            raise ValueError(
                f"Duplicate {self.source_index_key} found in the source batch."
            )

        self._validate_batch_tensors(batch)

        return indices

    def _compute_from_batch(
        self, batch: dict[str, Any], start_idx: int
    ) -> tuple[dict[str, Any], int]:
        """Return rows to stage and the next free output vector ID."""
        return batch, start_idx

    def _gold_table_schema_from_batch(self, batch: dict[str, Any]) -> dict[str, type]:
        """Infer stored tensor shapes without the leading batch axis."""
        # depending on the doer configuration, the intermediary table may finally include more gold columns
        # than provided by the source batch.
        schema = (
            self._get_minimal_source_schema_without_tensors() | self.minimal_gold_schema
        )
        if self.include_tensors_in_table:
            for key in self.tensors_specification:
                value = torch.as_tensor(batch[key])
                shape = tuple(value.shape[1:])
                if shape:
                    dtype = (
                        torch.float32 if value.dtype == torch.bfloat16 else value.dtype
                    )
                    array_type = (
                        torch.empty((), device="cpu", dtype=dtype).numpy().dtype.type
                    )
                    schema[key] = pxt.Array[shape, array_type]  # type: ignore[misc]
                else:
                    schema[key] = pxt.Float if value.is_floating_point() else pxt.Int

        schema[self.result_key] = self._RESULT_TYPE
        return schema

    def _define_state_to_resume_from(
        self, gold_table: Table, restrict_to: set[int] | None, restriction_idx_key: str
    ) -> tuple[set[int], dict[int, dict[int, set[str]]], set[str], int]:
        """Find completed IDs, missing cells, missing columns and the next free ID.

        The repair map groups missing column names by source ID and then by
        the primary ID of each stored row.

        A null result needs repair only if the stage computes that result while
        reading the source. Downstream operations populate their own pending rows.
        """
        if not self.allow_existing:
            raise ValueError(
                f"Table at path {self.table_path} already exists and allow_existing is set to False."
            )

        # validate the primary key is set
        check_pxt_table_has_primary_key(gold_table, {self.primary_index_key})

        # validate the gold table contains all the required keys except the tensors one that can be added later if needed
        tensors_columns = (
            set(self.tensors_specification) if self.include_tensors_in_table else set()
        )
        missing = self.required_intermediary_keys - set(gold_table.columns())
        missing_without_tensors = missing - tensors_columns
        if missing_without_tensors:
            raise ValueError(
                f"The table is missing required keys: {missing_without_tensors}"
            )

        for key in tensors_columns - missing:
            if self.tensors_specification[key].dim == 2:
                validate_vector_column(gold_table, key)

        id_col = get_expr_from_column_name(gold_table, self.source_index_key)

        completed = {
            row[self.source_index_key]
            for row in gold_table.select(id_col).distinct().collect()
        }

        expanded = self.primary_index_key != self.source_index_key
        primary_col = get_expr_from_column_name(gold_table, self.primary_index_key)
        next_id = max(completed, default=-1) + 1
        if expanded and completed:
            next_id = get_max_value_in_column(gold_table, primary_col) + 1

        repairs: dict[int, dict[int, set[str]]] = {}
        if not completed or (restrict_to is not None and not restrict_to):
            return completed, repairs, missing, next_id

        scope: Expr | None = None
        if restrict_to is not None:
            scope = get_expr_from_column_name(gold_table, restriction_idx_key).isin(
                restrict_to
            )

        identity = [id_col, primary_col] if expanded else [id_col]
        repairable = tensors_columns.copy()
        if self._COMPUTES_RESULT_DURING_STAGING:
            repairable.add(self.result_key)

        for key in repairable:
            condition = scope
            if key not in missing:
                column = get_expr_from_column_name(gold_table, key)
                absent = column == None  # noqa: E711
                condition = absent if scope is None else absent & scope
            query = gold_table.select(*identity)
            if condition is not None:
                query = query.where(condition)
            for row in query.collect():
                by_primary = repairs.setdefault(row[self.source_index_key], {})
                by_primary.setdefault(row[self.primary_index_key], set()).add(key)

        if expanded and repairs:
            # Include complete siblings to match each regenerated vector to its original ID.
            for row in (
                gold_table.where(id_col.isin(list(repairs))).select(*identity).collect()
            ):
                repairs[row[self.source_index_key]].setdefault(
                    row[self.primary_index_key], set()
                )

        completed.difference_update(repairs)

        return completed, repairs, missing, next_id

    def _source_query(self, source: Table) -> pxt.Query:
        """Project the operation's inputs before exporting the table for collation."""
        columns = source.columns()
        keys = self._validate_source_keys(set(columns))
        return source.select(
            *(get_expr_from_column_name(source, key) for key in columns if key in keys)
        )

    def _table_source_as_dataset(
        self,
        source: Table,
        completed: set[int],
        repairs: dict[int, dict[int, set[str]]],
    ) -> Dataset | None:
        """Filter completed IDs after applying the original input prefix limit."""
        query = self._source_query(source)

        # the gold table does not contain any completed or repairable rows, use the source as is
        if not completed and not repairs:
            return GoldPxtTorchDataset(query)

        # check that the source does not contain duplicate IDs, otherwise the computation cannot be resumed
        source_id = get_expr_from_column_name(source, self.source_index_key)
        ids = source.select(source_id)
        if self.max_batches is not None:
            ids = ids.limit(self.max_batches * self.batch_size)
        source_ids = [row[self.source_index_key] for row in ids.collect()]
        if len(set(source_ids)) != len(source_ids):
            raise ValueError(f"Duplicate {self.source_index_key} found in the source.")

        # if all source IDs are already completed, there is nothing to compute
        # however, if there are repairs, the computation cannot be resumed because the missing inputs cannot be filled
        still_to_complete = set(source_ids) - completed
        if not still_to_complete:
            if repairs:
                raise ValueError(f"Missing inputs cannot be filled: {sorted(repairs)}")
            return None

        # if there are IDs to complete, filter the source to only include those IDs
        return GoldPxtTorchDataset(query.where(source_id.isin(still_to_complete)))

    def _prepare_rows(
        self,
        batch: dict[str, Any],
        table: Table,
        repairs: dict[int, dict[int, set[str]]],
    ) -> list[dict[str, Any]]:
        """Fill only absent cells in existing rows and return the new rows."""

        pending: list[dict[str, Any]] = []
        for key in self.required_intermediary_keys:
            value = batch[key]
            # make a list of tensors a tensor
            if (
                isinstance(value, list)
                and value
                and isinstance(value[0], torch.Tensor)
                and value[0].ndim
            ):
                value = torch.stack(value)

            if isinstance(value, torch.Tensor) and value.ndim > 1:
                if value.dtype == torch.bfloat16:
                    value = value.float()
                batch[key] = value.detach().cpu().numpy()
        rows = make_batch_ready_for_table(
            batch, list(self.required_intermediary_keys), self.primary_index_key
        )
        if not repairs:
            return rows
        to_repair: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            idx = row[self.source_index_key]
            if idx in repairs:
                to_repair[idx].append(row)
            else:
                pending.append(row)
        updates: dict[frozenset[str], list[dict[str, Any]]] = defaultdict(list)
        for idx, computed in to_repair.items():
            stored = repairs.pop(idx)
            if len(computed) != len(stored):
                raise ValueError(
                    f"Cannot repair {self.source_index_key}={idx}: expected "
                    f"{len(stored)} rows, got {len(computed)}."
                )
            for primary_id, row in zip(sorted(stored), computed, strict=True):
                keys = stored[primary_id]
                if keys:
                    updates[frozenset(keys)].append(
                        {self.primary_index_key: primary_id} | {k: row[k] for k in keys}
                    )
        for group in updates.values():
            table.batch_update(group)
        return pending

    def stage_source(
        self,
        source: Dataset | Table,
        *,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Table:
        """Stage source rows, reusing completed rows and filling missing cells.

        For operations that compute results during staging, a missing result
        also triggers repair. Regenerated vectors must have the same count
        and order as the original vectors for that sample. Only missing cells
        are updated, preserving stored IDs and completed results.

        Args:
            source: Dataset or PixelTable table to process up to `max_batches` batches.
            restrict_to: IDs to process, or None for all IDs. Existing rows outside
                this set remain in the table.
            restriction_idx_key: Source identity column used for filtering. Defaults
                to `idx_vector`. Pass `idx` for sample-only sources.

        Returns:
            The intermediate table at `table_path`. When no rows match a
            restriction, a new table is empty and existing rows are preserved.
            Operations on precomputed vectors populate their results later.

        Raises:
            ValueError: If the restriction key, source data, or existing table is invalid.
        """
        if restriction_idx_key not in self._MINIMAL_SOURCE_GOLD_SCHEMA:
            raise ValueError(
                f"restriction_idx_key must be one of {list(self._MINIMAL_SOURCE_GOLD_SCHEMA)}."
            )

        gold_table = pxt.get_table(self.table_path, if_not_exists="ignore")

        # The table exists, but it may be missing some columns or rows.
        completed: set[int] = set()  # IDs of rows completely in the table
        repairs: dict[int, dict[int, set[str]]] = {}
        missing_columns: set[str] = set()  # Columns missing from the table
        next_id = 0  # Next free ID for new rows in the table
        if gold_table is not None:
            completed, repairs, missing_columns, next_id = (
                self._define_state_to_resume_from(
                    gold_table, restrict_to, restriction_idx_key
                )
            )

        infer_result_shape = (
            self._RESULT_TYPE is pxt.Array
            and self.force_fixed_result_shape
            and not completed
            and not repairs
            and (
                gold_table is None
                or gold_table.select().schema[self.result_key].matches(ArrayType())
            )
        )

        # get the dataset from the source
        # source as dataset is used directly, source as table is filtered to only include missing rows
        if isinstance(source, Table):
            dataset = self._table_source_as_dataset(source, completed, repairs)
            if dataset is None:
                assert gold_table is not None
                return gold_table
        else:
            dataset = source

        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )
        seen: set[int] = set()  # IDs of rows seen in the source
        pending: list[dict[str, Any]] = []  # rows waiting to be inserted into the table
        schema = (
            self._get_minimal_source_schema_without_tensors()
            | self.minimal_gold_schema
            | {self.result_key: self._RESULT_TYPE}
        )

        for batch in islice(loader, self.max_batches):
            indices = self._validate_batch(batch)

            # make sure there are no duplicate indices in the source across batches
            if seen & indices:
                raise ValueError(
                    f"Duplicate {self.source_index_key} found in the source."
                )
            seen.update(indices)

            # create the table if it does not exist yet, or add missing columns if it does
            if gold_table is None or missing_columns:
                schema = self._gold_table_schema_from_batch(batch)
                if gold_table is not None:
                    gold_table.add_columns(
                        {key: schema[key] for key in missing_columns}
                    )
                    missing_columns.clear()  # avoid going here again for the next batch

            if restrict_to is not None:
                excluded = (
                    set(torch.as_tensor(batch[restriction_idx_key]).tolist())
                    - restrict_to
                )
                if excluded:
                    batch = filter_batch_from_indices(
                        batch, excluded, restriction_idx_key
                    )

            if batch and indices & completed:
                batch = filter_batch_from_indices(
                    batch, completed, self.source_index_key
                )

            if not batch:
                continue

            batch.setdefault(self.result_key, [None] * len(batch["idx"]))
            start_id = next_id
            batch, next_id = self._compute_from_batch(batch, start_id)

            if not batch:
                continue

            if infer_result_shape and batch[self.result_key][0] is not None:
                shape = tuple(batch[self.result_key][0].shape)
                schema[self.result_key] = pxt.Array[shape, pxt.Float]  # type: ignore[misc]
                if gold_table is not None:
                    # A previous empty restriction left the result shape unknown.
                    gold_table.add_columns(
                        {self.result_key: schema[self.result_key]}, if_exists="replace"
                    )
            infer_result_shape = False

            if gold_table is None:
                gold_table = get_valid_table(
                    self.table_path, schema, primary_key=self.primary_index_key
                )

            # add rows to the gold table
            new_rows = self._prepare_rows(batch, gold_table, repairs)
            if self.primary_index_key != self.source_index_key and len(new_rows) < len(
                batch["idx"]
            ):
                next_id = start_id
                for row in new_rows:
                    row[self.primary_index_key] = next_id
                    next_id += 1
            pending.extend(new_rows)
            if len(pending) >= self.min_pxt_insert_size:
                gold_table.insert(pending)
                pending = []

        if (
            not seen
            and (not isinstance(source, Table) or self.include_tensors_in_table)
            and (gold_table is None or gold_table.count() == 0)
        ):
            raise ValueError(
                "No rows were processed, the gold table was not created or is empty."
            )

        if repairs:
            raise ValueError(f"Missing inputs cannot be filled: {sorted(repairs)}")

        if gold_table is None:
            return get_valid_table(
                self.table_path, schema, primary_key=self.primary_index_key
            )

        if pending:
            gold_table.insert(pending)

        return gold_table

    def estimate_computation_time(self, dataset: Dataset | Table) -> float | None:
        """Estimate the remaining time for samples with incomplete or absent results.

        Times `self.estimation_time_batch_count` initial batches, then extrapolates if the dataset's
        size is known.

        The estimate is extrapolated from the first batches only, so later batches can make the real
        computation slower than estimated; and with `restrict_to` the real computation can be
        faster.

        Args:
            dataset: The Dataset or PixelTable Table to estimate the computation time
                for. A Table is converted with the same GoldPxtTorchDataset wrapper
                as in `describe_in_table`.

        Returns:
            The estimated remaining computation time in seconds, or None when no
                estimate is possible: an empty dataset returns None, and a dataset of
                unknown size returns None after logging its average time per batch.
        """
        if isinstance(dataset, Table):
            dataset = GoldPxtTorchDataset(self._source_query(dataset))

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        batches_measured = 0

        start = time.perf_counter()
        for batch in islice(dataloader, self.estimation_time_batch_count):
            self._validate_batch(batch)
            self._compute_from_batch(batch, start_idx=0)
            batches_measured += 1
        elapsed = time.perf_counter() - start

        if batches_measured == 0:
            return None

        avg_time_per_batch = elapsed / batches_measured

        if hasattr(dataset, "__len__"):
            table = pxt.get_table(self.table_path, if_not_exists="ignore")
            already_computed = 0
            if table is not None and self.result_key in table.columns():
                already_computed = count_computed_elements(
                    table,
                    get_expr_from_column_name(table, self.result_key),
                    table.idx,
                )
            remaining = max(len(dataset) - already_computed, 0)
            total_batches = math.ceil(remaining / self.batch_size)
            return avg_time_per_batch * total_batches

        logger.info(
            f"{type(self).__name__}: average computation time per batch: {avg_time_per_batch:.4f}s"
        )
        return None


class GoldDoerFromSamples(GoldDoerWithTable, ABC):
    """Stage descriptions or vectors from samples identified by `idx`.

    During vectorization, targets can provide labels that would otherwise
    have to be supplied by the source.

    Attributes:
        data_key: Column containing model inputs or embeddings.
        target_key: Optional source column for target filtering.
        target_to_label: Mapping from target values to generated labels.
        vectorizer: Tool that expands a sample into vectors, if configured.
    """

    _RESULT_TYPE: type = pxt.Array
    data_key: str
    target_key: str
    target_to_label: dict[tuple[int, ...], str] | None
    vectorizer: "GoldTensorVectorizationTool | None"

    @abstractmethod
    def _compute_from_batch(
        self, batch: dict[str, Any], start_idx: int
    ) -> tuple[dict[str, Any], int]:
        """Compute descriptions or vectors and return the next available ID."""

    @property
    def tensors_specification(self) -> dict[str, ValidateBatchedTensorOptions]:
        """Require model inputs or embeddings of variable rank."""
        return {self.data_key: ValidateBatchedTensorOptions()}

    @property
    def required_source_keys(self) -> set[str]:
        """Exclude labels that can be derived from a target."""
        keys = super().required_source_keys
        if (
            self.vectorizer is not None
            and self.target_to_label is not None
            and self.label_key is not None
        ):
            keys.discard(self.label_key)
        return keys

    def _source_keys(self, available: set[str]) -> set[str]:
        keys = self.required_source_keys
        if self.vectorizer is not None and self.target_key in available:
            keys.add(self.target_key)
        elif self.label_key is not None:
            keys.add(self.label_key)
        return keys


class GoldDoerFromVectors(GoldDoerWithTable):
    """GoldDoer working from a vectorized input and storing results in a table.

    Table rows or collated dictionaries require nonnegative integer IDs `idx`
    (sample, may repeat) and `idx_vector` (unique). Supply one finite floating-point
    vector of shape `(D,)` per row under `vectorized_key`, giving a batch of shape
    `(B, D)` for B vectors of width D. Include configured label and retained columns.
    Subclasses define the result column type and may extend `tensors_specification`.
    Dataset input tensors are staged for subsequent computation. Tables retain their
    tensors in the source unless copying is enabled.

    Attributes:
        table_path: Path to the PixelTable table where results are stored.
        result_key: Column containing the result per row.
        vectorized_key: Column containing a vector per row.
        chunk: Optional positive number of vectors per computation chunk.
        random_state: Optional nonnegative seed for randomized operations.
        include_tensors_in_table: Whether to copy input tensors from a Table. The columns to add are
            determined by `tensors_specification`.
        allow_existing: Whether to allow using existing tables. Defaults to True.
        drop_table: Whether to drop intermediate tables. Defaults to False.
        max_batches: Optional maximum number of batches to process.
        collate_fn: Function to collate dataset samples into batches. If None,
            `collate_keeping_sequences_as_sequences` is used.
        to_keep_schema: Optional schema for additional columns to preserve.
        min_pxt_insert_size: Minimum number of rows to accumulate before inserting
            into PixelTable. Defaults to 100.
        batch_size: Batch size used when iterating over the data. Defaults to 1.
        num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
        label_key: Optional key for label stratification.

    Note:
        This is the base class for features instantiating data orchestration that
        populate an intermediate table.  `_MINIMAL_SOURCE_GOLD_SCHEMA` defines the minimal
        expected columns in the intermediary table. Each subclass should adapt it if needed.
    """

    _MINIMAL_SOURCE_GOLD_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }
    _PRIMARY_INDEX_KEY: str = "idx_vector"
    _COMPUTES_RESULT_DURING_STAGING = False

    def __init__(
        self,
        table_path: str,
        result_key: str,
        vectorized_key: str,
        include_tensors_in_table: bool = False,
        allow_existing: bool = True,
        drop_table: bool = False,
        max_batches: int | None = None,
        collate_fn: Callable | None = None,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        label_key: str | None = None,
        chunk: int | None = None,
        random_state: int | None = None,
    ) -> None:
        """Initialize a table operation on existing vectors.

        Args:
            table_path: Path to the PixelTable table where results are stored.
            result_key: Column name for the result of the operation.
            vectorized_key: Column containing a vector per row.
            chunk: Optional positive number of vectors per computation chunk.
            random_state: Optional nonnegative seed for randomized operations.
            include_tensors_in_table: Whether to copy input tensors from a Table.
            allow_existing: Whether to allow using existing tables. Defaults to True.
            drop_table: Whether to drop intermediate tables. Defaults to False.
            max_batches: Optional maximum number of batches to process.
            collate_fn: Function to collate dataset samples into batches. If None,
                `collate_keeping_sequences_as_sequences` is used.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Minimum number of rows to accumulate before inserting
                into PixelTable. Defaults to 100.
            batch_size: Batch size used when iterating over the data. Defaults to 1.
            num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
            label_key: Optional key for label stratification.

        Raises:
            ValueError: If a key attribute is named after an identity column, if key
                attributes share the same value, or if `to_keep_schema` defines an
                identity column. A specified chunk must be a positive integer and
                a specified random state must be a nonnegative integer.
        """
        validate_scalar(
            chunk,
            "chunk",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )
        validate_scalar(
            random_state,
            "random_state",
            kind="integer",
            require_nonnegative=True,
            allow_none=True,
        )
        self.chunk = chunk
        self.random_state = random_state
        self.vectorized_key = vectorized_key
        super().__init__(
            table_path=table_path,
            result_key=result_key,
            include_tensors_in_table=include_tensors_in_table,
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
    def tensors_specification(self) -> dict[str, ValidateBatchedTensorOptions]:
        """Require one vector per source row."""
        return {
            self.vectorized_key: ValidateBatchedTensorOptions(dim=2, kind="floating")
        }

    def _validate_batch_tensors(self, batch: dict[str, Any]) -> None:
        vectors = torch.as_tensor(batch[self.vectorized_key])
        batch[self.vectorized_key] = vectors
        validate_batched_tensor(
            vectors, 2, len(batch["idx"]), self.vectorized_key, kind="floating"
        )

    def stage_source(
        self,
        source: Dataset | Table,
        *,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> Table:
        """Stage vectors with the same arguments and return value as `GoldDoerWithTable.stage_source`.

        Dataset inputs always store tensors. Table inputs respect `include_tensors_in_table`.
        """
        configured = self.include_tensors_in_table
        try:
            self.include_tensors_in_table = configured or not isinstance(source, Table)
            return super().stage_source(
                source, restrict_to=restrict_to, restriction_idx_key=restriction_idx_key
            )
        finally:
            self.include_tensors_in_table = configured

    def estimate_computation_time(self, dataset: Dataset | Table) -> float | None:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement estimate_computation_time yet. "
        )
