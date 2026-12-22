import math
import time
from abc import abstractmethod, ABC
from collections import defaultdict
from itertools import islice
from logging import getLogger
from typing import Callable, Any

import pixeltable as pxt
import torch
from pixeltable import Table
from pixeltable.exprs.expr import Expr
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from goldener import GoldPxtTorchDataset
from goldener.pxt_utils import (
    check_pxt_table_has_primary_key,
    get_valid_table,
    get_expr_from_column_name,
    make_batch_ready_for_table,
    get_sample_row_from_idx,
    count_computed_elements,
)

from goldener.torch_utils import (
    collate_keeping_sequences_as_sequences,
    get_dataset_sample_dict,
)
from goldener.utils import validate_batched_tensor, filter_batch_from_indices, validate_scalar

logger = getLogger(__name__)


class GoldDoer(ABC):
    """Shared initialization for data-orchestration features.

    Note:
        This is the base class for features instantiating data orchestration.

    Attributes:
        allow_existing: Whether to allow using existing tables. Defaults to True.
        drop_table: Whether to drop intermediate tables. Defaults to False.
        max_batches: Optional maximum number of batches to process.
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
        """
        self.allow_existing = allow_existing
        self.drop_table = drop_table
        self.max_batches = max_batches


class GoldDoerWithTable(GoldDoer, ABC):
    """Shared initialization for data-orchestration features that populate intermediate tables.

    The column names of the table are validated at initialization.
    `_GOLD_INDEX_KEYS` holds `idx` and `idx_vector`, keys used to find back the samples after computation.
    Those names are merged with the keys of `_MINIMAL_SCHEMA`, and that merged set is what collision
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
        populate an intermediate table. `_MINIMAL_SCHEMA` defines the minimal
        expected columns in the intermediary table. Each subclass should adapt it if needed.
        `idx_vector` stays reserved through `_GOLD_INDEX_KEYS` when a subclass schema
        does not list it.
    """

    _GOLD_INDEX_KEYS: frozenset[str] = frozenset({"idx", "idx_vector"})
    _MINIMAL_GOLD_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
    }
    _RESULT_TYPE: type = pxt.Float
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
                identity column.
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
        self.min_pxt_insert_size = min_pxt_insert_size
        validate_scalar(
            batch_size,
            "batch_size",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False
        )
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.label_key = label_key
        self.result_key = result_key
        validate_scalar(
            estimation_time_batch_count,
            "estimation_time_batch_count",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False
        )
        self.estimation_time_batch_count = estimation_time_batch_count
        self._validate_column_names()
    
    @abstractmethod
    @property
    def tensors_specification(self) -> dict[str, int | None]:
        """Return a dictionary mapping tensor keys with their expected dimension in a batch.

        Each key corresponds to a tensor in the input data, and the value 
        is the number of dimensions expected for that tensor in a batch.
        If the value is None, the tensor can have any number of dimensions.
        """

    @property
    def required_source_keys(self) -> set[str]:
        """Return the set of keys required in the source dataset or table."""
        source_keys = set(self._get_minimal_source_schema_without_tensors().keys())
        source_keys |= set(self.tensors_specification.keys())
        return source_keys

    @property
    def required_intermediary_keys(self) -> set[str]:
        """Return the set of keys required in the intermediary table."""
        intermediary_keys = set(self._get_minimal_source_schema_without_tensors().keys())
        if self.include_tensors_in_table:
            intermediary_keys |= set(self.tensors_specification.keys())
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
        """Return the minimal gold schema not including keys customizable for the doer.

        It can be customized by subclasses if needed.
        """
        return self._MINIMAL_GOLD_SCHEMA
    
    def _key_attributes(self) -> dict[str, str]:
        """Return string attributes whose names contain `key`.

        `None` values are omitted. Non-string values are omitted.
        """
        return {
            name: value
            for name, value in vars(self).items()
            if "key" in name and isinstance(value, str)
        }

    def _identity_column_names(self) -> set[str]:
        """Return `_MINIMAL_SCHEMA` keys merged with `_GOLD_INDEX_KEYS`."""
        return set(self._MINIMAL_GOLD_SCHEMA) | set(self._GOLD_INDEX_KEYS)

    def _validate_key_attributes(self) -> None:
        """Reject customizable keys that use a merged identity name.

        Raises:
            ValueError: If a customizable key equals a name in
                `_GOLD_INDEX_KEYS` merged with the keys of `_MINIMAL_SCHEMA`.
        """
        identity_columns = self._identity_column_names()
        for name, value in self._key_attributes().items():
            if value in identity_columns:
                raise ValueError(
                    f"{name}='{value}' collides with the identity column '{value}'."
                )

    def _validate_column_names(self) -> None:
        """Check merged identity names, duplicate keys, and kept columns.

        Customizable keys are checked by `_validate_key_attributes`. The
        identity set is the keys of `_MINIMAL_SCHEMA` merged with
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
        key_attributes = self._key_attributes()
        identity_columns = self._identity_column_names()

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
    
    def _get_sample_from_source(
        self, 
        source: Table | Dataset,
        source_minimal_schema: dict[str, type | None],
    ) -> dict[str, Any]:
        expected_keys = list(source_minimal_schema.keys()) + list(self.tensors_specification.keys())
        
        if isinstance(source, Table):
            row = next(iter(source.sample(1).collect()), None)
            if row is None:
                raise ValueError(
                    f"Source table at {self.table_path} is empty, cannot sample vectorized data for schema inference."
                )

            sample = get_sample_row_from_idx(
                source,
                idx_key=self.primary_index_key,
                idx=row[self.primary_index_key][0],
                collate_fn=self.collate_fn,
                expected_keys=expected_keys,
            )
        else:
            assert isinstance(source, Dataset)
            sample = get_dataset_sample_dict(
                source,
                collate_fn=self.collate_fn,
                expected=expected_keys,
            )
        
        return sample
    
    def _get_input_tensors_schema(
        self, 
        sample: dict[str, Any],
    ) -> dict[str, type]:
        """Get the schema of the input tensors from a sample."""
        tensors_schema = {}
        for key, dim in self.tensors_specification.items():
            value = sample[key].squeeze(0).detach().cpu().numpy()
            shape = value.shape
            if shape[0] == 0:
                raise ValueError(
                    f"Tensor key '{key}' has shape {shape}, but expected to be a non-empty tensor."
                )

            if dim is not None and len(shape) != dim:
                raise ValueError(
                    f"Tensor key '{key}' has shape {shape}, but expected to have {dim} dimensions."
                )

            tensors_schema[key] = pxt.Array[value.shape, pxt.Float]
        
        return tensors_schema
            
    def _get_minimal_source_schema_without_tensors(self) -> dict[str, type | None]:
        """Minimal entries expected in the source dataset or table.
        
        It includes the `_MINIMAL_SCHEMA` entries, any additional columns 
        specified in `to_keep_schema`, and the label column if `label_key` is set.
        
        Each subclass can override this method to add more expected 
        columns specific to its operation.
        """
        minimal_source_schema: dict[str, type | None] = self._MINIMAL_GOLD_SCHEMA.copy()
        if self.to_keep_schema is not None:
            minimal_source_schema |= self.to_keep_schema
        if self.label_key is not None:
            minimal_source_schema[self.label_key] = pxt.String | None
        
        return minimal_source_schema

    def _get_intermediary_table(
        self, minimal_schema: dict[str, type | None]
    ) -> Table:
        existing = pxt.get_table(self.table_path, if_not_exists="ignore")

        if existing is not None:
            if not self.allow_existing:
                raise ValueError(
                    f"Table at path {self.table_path} already exists while allow_existing is False."
                )
            # idx vector must be unique and non-null, so it is a primary key.
            check_pxt_table_has_primary_key(existing, set(self.primary_index_key))

        table = get_valid_table(
            existing if existing is not None else self.table_path,
            minimal_schema,
            primary_key=self.primary_index_key,
        )
        if self.result_key not in table.columns():
            table.add_columns({self.result_key: self._RESULT_TYPE})
        return table

    def _get_source_as_dataset(
        self,
        source: Table | Dataset,
        idx_col: Expr,
        missing_indices: set[int],
        staged_indices: set[int],
        minimal_source_schema: dict[str, type | None],
        restriction_idx_key: str | None,
        restrict_to: set[int] | None,
    ) -> GoldPxtTorchDataset | Dataset | None:
        """Get the dataset to stage data from the source to the intermediary table.

        Source dataset are always returned as-is. If the source is a Table,
        it is filtered to only include rows that are missing in the intermediary table.

        The missing indices are only added if they match the restriction criteria, if any.

        If there are no missing indices or if the maximum number of batches has been reached, None is returned.
        """
        if isinstance(source, Dataset):
            return source

        # when the intermediary table already has all the rows from the source,
        # or when we have reached the maximum number of batches, we can skip staging.
        if not missing_indices:
            return None
        if self.max_batches is not None and len(staged_indices) >= self.max_batches * self.batch_size:
            return None

        # filter the source table to only include rows that are missing in the intermediary table
        filter_indices = idx_col.isin(missing_indices)
        if restrict_to is not None and restriction_idx_key is not None:
            restriction_col = get_expr_from_column_name(source, restriction_idx_key)
            filter_indices &= restriction_col.isin(restrict_to)

        pool = source.where(filter_indices)
        if pool.count() == 0:
            return None

        return GoldPxtTorchDataset(
            source.where(filter_indices).select(
                *[get_expr_from_column_name(source, key) for key in minimal_source_schema]
            ),
            keep_cache=False,
        )

    def _get_intermediary_table_and_source_dataset(
        self,
        source: Dataset | Table,
        *,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> tuple[Dataset | GoldPxtTorchDataset | None, Table]:
        """Get the intermediary table and the source dataset to stage data.

        The intermediary table is loaded or created with the minimal schema. It must contain the result
        and `_MINIMAL_SCHEMA` columns. Any additional columns specified in `to_keep_schema` are also .
        If `include_tensors_in_table` is True, the intermediary table will also include
        the tensor columns specified in `tensors_specification`.

        If the table already exists, it is validated to ensure it has the correct schema and primary key.
        If it does not exist, it is created with the minimal schema.

        The source dataset is returned as-is if the input is a Dataset.
        If the input is a Table, it is filtered to only include rows that
        are missing in the intermediary table.
        """
        if bool(restrict_to) != bool(restriction_idx_key):
            raise ValueError("restriction_idx_key must be set together simultaneously.")

        if restriction_idx_key not in self._MINIMAL_GOLD_SCHEMA:
            raise ValueError(
                f"restriction_idx_key must be one of {self._MINIMAL_GOLD_SCHEMA}, but got {restriction_idx_key}."
            )

        minimal_source_schema = self._get_minimal_source_schema_without_tensors()
        sample = self._get_sample_from_source(source, minimal_source_schema)
        tensor_schema = self._get_input_tensors_schema(sample)

        # intermediary table include or not the tensor columns depending on `include_tensors_in_table`
        if self.include_tensors_in_table:
            minimal_source_schema |= tensor_schema
            minimal_intermediary_schema = minimal_source_schema.copy()
        else:
            minimal_intermediary_schema = minimal_source_schema.copy()
            minimal_source_schema |= tensor_schema

        minimal_intermediary_schema[self.result_key] = self._RESULT_TYPE | None

        # load back old table if it exists, or create a new one with the minimal schema
        intermediary_table = self._get_intermediary_table(minimal_intermediary_schema)

        if isinstance(source, Table):
            idx_col = get_expr_from_column_name(source, self.primary_index_key)
            staged_indices = {
                row[self.primary_index_key]
                for row in intermediary_table.select(idx_col).collect()
            }
            expected_indices = {
                row[self.primary_index_key] for row in source.select(idx_col).collect()
            }
            missing_indices = expected_indices - staged_indices
            source_dataset = self._get_source_as_dataset(
                source,
                idx_col,
                missing_indices,
                staged_indices,
                minimal_source_schema,
                restriction_idx_key,
                restrict_to,
            )
        else:
            source_dataset = source

        return source_dataset, intermediary_table

    def _prepare_batch(
        self,
        batch: dict[str, Any],
        expected_keys: set[str],
        ignore: set[int],
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx",
    ) -> tuple[dict[str, Any], set[int]]:
        """Prepare a batch for processing.

        It checks that the batch is a dictionary and contains all expected keys.

        If `restrict_to` is provided, it filters the batch to only include rows
        with indices in `restrict_to`. If `ignore` is provided, it filters out
        rows with indices in `ignore`.

        It also validates the indices and tensors in the batch.

        if the result key is not present in the batch, it initializes it with None values.
        """
        if not isinstance(batch, dict):
            raise ValueError(
                "Sample must be a dictionary after applying the collate_fn."
            )
        for key in expected_keys:
            if key not in batch:
                raise ValueError(
                    f"Source dataset does not contain the required column {key}."
                )
        
        indices = self._validate_indices(batch)
        
        if restrict_to is not None:
            to_remove = {
                int(idx.item()) if isinstance(idx, torch.Tensor) else int(idx)
                for idx in batch[restriction_idx_key]
            } - restrict_to
            if to_remove:
                batch = filter_batch_from_indices(batch, to_remove, restriction_idx_key)

            if not batch:
                return {}, indices

        if ignore:
            batch = filter_batch_from_indices(batch, ignore, self.primary_index_key)
            
            if not batch:
                return {}, indices

        self._validate_batch_tensors(batch)

        if self.result_key not in batch:
            batch[self.result_key] = [
                None for _ in range(len(batch[self.primary_index_key]))
            ]

        return batch, indices

    def _validate_indices(self, batch: dict[str, Any]) -> set[int]:
        """Validate the tensors in the batch against the expected specification."""
        indices: set[int] = set()
        for key in self._MINIMAL_GOLD_SCHEMA:
            validate_batched_tensor(
                torch.as_tensor(batch[key]),
                dim=1,
                batch_size=None,
                name=key,
                kind="integer",
                require_nonnegative=True,
            )
        
            if key == self.primary_index_key:
                indices_list = [
                    int(idx.item()) if isinstance(idx, torch.Tensor) else int(idx)
                    for idx in batch[key]
                ]
                indices = set(indices_list)
                if len(indices) != len(indices_list):
                    raise ValueError(
                        f"Duplicate indices found in the batch for key '{key}'."
                    )
        
        if not indices:
            raise ValueError(
                f"No valid indices found in the batch for key '{self.primary_index_key}'."
            )
        
        return indices

    def _validate_batch_tensors(self, batch: dict[str, Any]) -> None:
        """Validate the tensors in the batch against the expected specification.

        Each key in `self.tensors_specification` is checked to ensure that
        the corresponding tensor in the batch has the expected number of dimensions.
        If the expected dimension is None, the tensor can have any number of dimensions.

        The tensors are also checked to ensure they are floating-point tensors.

        Child classes must implement this method to provide specific validation logic for their tensors.
        """
        for key, dim in self.tensors_specification.items():
            validate_batched_tensor(
                torch.as_tensor(batch[key]),
                dim=dim if dim is not None else None,
                batch_size=None,
                name=key,
                kind="floating",
            )

    def _compute_from_batch(
        self,
        batch: dict[str, Any], start_idx: int
    ) -> tuple[dict[str, Any], int]:
        """Compute new elements to add in the batch.

        Child classes must implement this method to provide specific computation logic for their operation.

        Args:
            batch: A dictionary containing the batch data.

        Returns:
            The input batch dictionary updated with the computed results.
                The result should be stored in the column specified by `self.result_key`.
        """
        return batch, start_idx

    def _insert_source_data_in_intermediary_table(
        self,
        dataset_to_stage: Dataset | GoldPxtTorchDataset,
        intermediary_table: Table,
        restrict_to: set[int] | None,
        restriction_idx_key: str,
    ) -> None:
        """Insert the missing data from the source dataset into the intermediary table.

        The source must contain all the keys required by the intermediary table, including `_MINIMAL_SCHEMA` keys,
        any additional columns specified in `to_keep_schema`, and the tensor columns specified
        in `tensors_specification`.
        """
        dataloader = DataLoader(
            dataset_to_stage,
            batch_size=self.batch_size,
            collate_fn=self.collate_fn,
            num_workers=self.num_workers,
        )

        # the vectors already present in the analysis table will be excluded
        # from the batches to process. It avoids duplicates and speeds up processing
        # idx_vector is the primary key of the intermediary table, so it is unique and non-null.
        index_col = get_expr_from_column_name(intermediary_table, self.primary_index_key)
        already_in_intermediary = {
            int(row[self.primary_index_key])
            for row in intermediary_table.select(
                index_col
            ).collect()
        }
        seen_in_source: set[int] = set()

        required_source_keys = self.required_source_keys
        required_intermediary_keys = self.required_intermediary_keys
        pending: list[dict[str, Any]] = []
        max_samples: int | None = (
            self.max_batches * self.batch_size if self.max_batches is not None else None
        )
        start_idx = (
            0
            if not already_in_intermediary
            else max(already_in_intermediary) + 1
        )
        for batch_idx, batch in enumerate(
            tqdm(
                dataloader,
                desc=f"Staging rows for {self.table_path}",
                total=len(dataloader) if hasattr(dataset_to_stage, "__len__") else None,
            )
        ):
            if (
                max_samples is not None
                and (len(seen_in_source) + len(already_in_intermediary)) >= max_samples
            ):
                break

            batch, batch_indices = self._prepare_batch(
                batch,
                expected_keys=required_source_keys,
                ignore=already_in_intermediary,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )

            for idx in batch_indices:
                if idx in seen_in_source:
                    raise ValueError(f"Duplicate idx_vector {idx} found in the source.")
                else:
                    seen_in_source.add(idx)

            for key in required_intermediary_keys:
                value = batch[key]
                if isinstance(value, torch.Tensor):
                    if value.dtype == torch.bfloat16:
                        value = value.float()
                    batch[key] = value.detach().cpu().numpy()

            batch, start_idx = self._compute_from_batch(batch, start_idx=start_idx)

            batch_as_list = make_batch_ready_for_table(
                batch,
                list(required_intermediary_keys),
                self.primary_index_key,
            )

            pending.extend(batch_as_list)
            if len(pending) >= self.min_pxt_insert_size:
                intermediary_table.insert(pending)
                pending = []

        if pending:
            intermediary_table.insert(pending)
    
    def estimate_computation_time(self, dataset: Dataset | Table) -> float | None:
        """Estimate the remaining computation time for the computation.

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
            dataset = GoldPxtTorchDataset(dataset)

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        batches_measured = 0

        start = time.perf_counter()
        for batch in islice(dataloader, self.estimation_time_batch_count):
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
            f"GoldDescriptor: average computation time per batch: {avg_time_per_batch:.4f}s"
        )
        return None


class GoldDoerFromVectors(ABC, GoldDoerWithTable):
    """GoldDoer working from a vectorized input and storing results in a table.

    The column names of the table are validated at initialization.
    `_GOLD_INDEX_KEYS` holds `idx` and `idx_vector` (see parent class). Those names are merged with
    the keys of `_MINIMAL_SCHEMA`, and that merged set is what collision
    checks treat as identity columns. A customizable key cannot use a name in
    the merged set. Customizable keys also cannot share one value across two
    attributes. `to_keep_schema` cannot redefine a name in the merged set.
    Child classes must set their own attributes before calling
    `super().__init__()`.

    The child class must override:
    - _RESULT_TYPE: to fix the type of the result column in the table.
    - `vector_keys` to return the set of keys that contain vectorized data
    to optionally save in the internal table depending on `include_vectors_in_table` or if the input is a dataset.
    The default implementation returns a set containing `self.vectorized_key`.

    Attributes:
        table_path: Path to the PixelTable table where results are stored.
        result_key: Column containing the result per row.
        vectorized_key: Column containing a vector per row.
        include_vectors_in_table: Whether to copy vectors from Table inputs. The columns to add are
            determined by `vector_keys`.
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
        populate an intermediate table.  `_MINIMAL_SCHEMA` defines the minimal
        expected columns in the intermediary table. Each subclass should adapt it if needed.
    """
    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }

    def __init__(
        self,
        table_path: str,
        result_key: str,
        vectorized_key: str,
        include_vectors_in_table: bool = False,
        allow_existing: bool = True,
        drop_table: bool = False,
        max_batches: int | None = None,
        collate_fn: Callable | None = None,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        label_key: str | None = None,
    ) -> None:
        """Initialize the GoldDoerWithTable.

        Args:
            table_path: Path to the PixelTable table where results are stored.
            result_key: Column name for the result of the operation.
            vectorized_key: Column containing a vector per row.
            include_vectors_in_table: Whether to copy vectors from Table inputs.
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
                identity column.
        """
        super().__init__(
            table_path=table_path,
            result_key=result_key,
            allow_existing=allow_existing,
            drop_table=drop_table,
            max_batches=max_batches,
            collate_fn=collate_fn,
            to_keep_schema=to_keep_schema,
            min_pxt_insert_size=min_pxt_insert_size,
            batch_size=batch_size,
            num_workers=num_workers,
            label_key=label_key
        )
        self.vectorized_key = vectorized_key
        self.include_vectors_in_table = include_vectors_in_table

        self._validate_column_names()

    def _get_intermediary_table_and_source_dataset(
        self,
        source: Dataset | Table,
        *,
        restrict_to: set[int] | None = None,
        restriction_idx_key: str = "idx_vector",
    ) -> tuple[Dataset | GoldPxtTorchDataset | None, Table]:

        source_dataset, intermediary_table = super()._get_intermediary_table_and_source_dataset(
            source,
            restrict_to=restrict_to,
            restriction_idx_key=restriction_idx_key,
        )
        if source_dataset is not None:
            self._insert_source_data_in_intermediary_table(
                source_dataset,
                intermediary_table,
                restrict_to=restrict_to,
                restriction_idx_key=restriction_idx_key,
            )

        return source_dataset, intermediary_table

    def estimate_computation_time(self, dataset: Dataset | Table) -> float | None:
        raise NotImplementedError(
            f"{self.__class__.__name__} does not implement estimate_computation_time yet. "
        )








            
    






