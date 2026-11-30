"""Utilities to store and read the results of Goldener.

All the steps of Goldener store their results locally, in tables. This module gathers the helpers to create and
query these tables, and `GoldPxtTorchDataset`, a PyTorch dataset reading such a table while restoring the original
shape of the array columns.
"""

from typing import Literal, Any, Iterator, Callable
import shutil
import uuid

import pixeltable as pxt
from pixeltable import Query
from pixeltable.catalog import Table, retry_loop
from pixeltable.exprs import Expr
import pixeltable.functions as pxtf

import torch
from pixeltable.type_system import ArrayType
from pixeltable.utils.pytorch import PixeltablePytorchDataset

from goldener.torch_utils import UniqueDataset
from goldener.utils import get_ratios_for_counts


def get_expr_from_column_name(table: Table, column_name: str) -> Expr:
    """Get the expression object for a given column name in a PixelTable table.

    Args:
        table: The PixelTable table.
        column_name: The name of the column.

    Returns:
        pxt.Expr: The expression object corresponding to the column name.

    Raises:
        ValueError: If the column name does not exist in the table schema.
    """
    if column_name not in table.columns():
        raise ValueError(f"Column '{column_name}' does not exist in the table schema.")

    return getattr(table, column_name)


def create_pxt_dirs_for_path(table_path: str) -> None:
    """Create necessary PixelTable directories for a given table path.

    Args:
        table_path: The full path of the PixelTable table (e.g., 'dir1.dir2.table_name').
    """
    pxt_path_split = table_path.split(".")
    for pxt_dir_idx in range(len(pxt_path_split) - 1):
        pxt_dir = ".".join(pxt_path_split[0 : pxt_dir_idx + 1])
        pxt.create_dir(pxt_dir, if_exists="ignore")


def create_pxt_table_from_sample(
    table_path: str,
    sample: dict,
    unwrap: bool = False,
    add: dict[str, Any] | None = None,
    if_exists: Literal["error", "replace_force"] = "error",
) -> Table:
    """Create a PixelTable table from a sample dictionary.

    Args:
        table_path: The full path of the PixelTable table to create (e.g., 'dir1.dir2.table_name').
        sample: A dictionary representing a single sample, where keys are column names and values are the corresponding data.
        unwrap: Whether to unwrap (only take first element) tensors/lists in the sample.
        add: Additional key-value pairs to add to the sample before creating the table.
        if_exists: Behavior if the table already exists. Options are 'error' or 'replace_force'.

    Raises:
        ValueError: If a key in `add` already exists in `sample`.
    """
    create_pxt_dirs_for_path(table_path)

    if unwrap:
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                # Only initial tensors will have a batch dimension added by the collate_fn
                # otherwise, they were initially single values (float or int)
                if value.ndim > 1:
                    sample[key] = value.squeeze(0)
                else:
                    sample[key] = value.item()
            else:
                # non tensor values are expected to be lists of single values
                sample[key] = value[0]

    if add is not None:
        for key, value in add.items():
            if key in sample:
                raise ValueError(f"Key '{key}' already exists in the sample.")
            sample[key] = value

    pxt_table = pxt.create_table(
        table_path,
        source=[
            {
                key: (value.numpy() if isinstance(value, torch.Tensor) else value)
                for key, value in sample.items()
            }
        ],
        if_exists=if_exists,
    )

    pxt_table.where(pxt_table.idx == 0).delete()  # remove the initial sample

    return pxt_table


def set_value_to_idx_rows(
    table: Table,
    col_expr: Expr,
    idx_expr: Expr,
    indices: set[int],
    value: int | float | str | None,
) -> None:
    """Set a column to a specific value for rows with given indices in a PixelTable table.

    Args:
        table: The PixelTable table. Must contain an 'idx' column.
        col_expr: The column expression to be set.
        idx_expr: The column expression for the index.
        indices: List of row indices to update.
        value: The value to set the column to.
    """
    table.where(idx_expr.isin(indices)).update({col_expr.display_str(): value})


class GoldPxtTorchDataset(PixeltablePytorchDataset):
    """A Pixeltable PyTorch Dataset that reshapes array columns to their original shapes.

    This class intends to solve a current issue in Pixeltable dataset where array columns
    are flattened when converted to PyTorch datasets. This class reshapes those columns
    back to their original shapes during iteration.

    Attributes:
        shapes: A dictionary mapping column names of arrays to their original shapes.
        keep_cache: Whether to keep the cached parquet files after the dataset is garbage collected.
        path: Path to directory containing cached parquet files.
        image_format: Image format ('np' or 'pt').
    """

    def __init__(self, source: Table | Query, keep_cache: bool = False) -> None:
        """Initialize the GoldPxtTorchDataset.

        Args:
            source: The PixelTable Table or Query to convert to a PyTorch dataset.
            keep_cache: Whether to keep the cached parquet files after the dataset is garbage collected.
        """

        self.shapes = (
            get_array_column_shapes_from_table(source)
            if isinstance(source, Table)
            else get_array_column_shapes_from_query(source)
        )
        self.keep_cache = keep_cache

        pxt.create_dir("tmp", if_exists="ignore")
        snapshot_path = f"tmp/snapshot_{uuid.uuid4().hex}"
        snapshot = pxt.create_snapshot(snapshot_path, source)
        assert snapshot is not None
        try:
            self._length = snapshot.count()
            torch_dataset = snapshot.to_pytorch_dataset()
        finally:
            pxt.drop_table(snapshot_path, force=True)
        assert isinstance(torch_dataset, PixeltablePytorchDataset)
        super().__init__(torch_dataset.path, torch_dataset.image_format)

    def __len__(self) -> int:
        """Get the number of samples in the dataset.

        The count is captured from the source at conversion time, as the dataset
        iterates over a snapshot of the source stored as parquet files.

        Returns:
            The number of samples in the dataset.
        """
        return self._length

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Iterate over the dataset, reshaping array columns to their original shapes.

        Yields:
            Dictionary representing a single sample with properly shaped array columns.
        """
        super_iterator = super().__iter__()
        for item in super_iterator:
            yield {
                key: value
                if key not in self.shapes
                else value.reshape(self.shapes[key])
                for key, value in item.items()
            }

    def __del__(self) -> None:
        """Clean up cached parquet files when the dataset is destroyed.

        This method removes the cache directory created by PixeltablePytorchDataset
        to prevent accumulation of temporary files.
        """
        if self.path.exists() and not self.keep_cache:
            shutil.rmtree(self.path, ignore_errors=True)


def get_array_column_shapes_from_table(table: Table) -> dict[str, tuple[int, ...]]:
    """Get the shapes of array columns in a PixelTable table.

    Args:
        table: The PixelTable table.

    Returns:
        A dictionary mapping column names of array columns to their shapes.
    """
    shapes = {}
    for col_name in table.columns():
        col_expr = get_expr_from_column_name(table, col_name)
        col_expr_dict = col_expr.col_type.as_dict()
        if col_expr_dict["_classname"] == "ArrayType":
            shapes[col_name] = tuple(col_expr_dict["shape"])

    return shapes


def get_array_column_shapes_from_query(query: Query) -> dict[str, tuple[int, ...]]:
    """Get the shapes of array columns in a PixelTable Query.

    Args:
        query: The PixelTable Query.

    Returns:
        A dictionary mapping column names of array columns to their shapes.
    """
    shapes = {}

    for col_name, col_type in query.schema.items():
        if isinstance(col_type, ArrayType):
            shape = col_type.shape
            assert shape is not None
            shapes[col_name] = tuple(s for s in shape if s is not None)

    return shapes


def get_distinct_value_and_count_in_column(
    table: Table,
    col_expr: Expr,
) -> dict[Any, int]:
    """Get distinct values and their counts in a specified column of a PixelTable table.

    Args:
        table: The PixelTable table.
        col_expr: The column expression to analyze.

    Returns:
        A dictionary mapping distinct values to their counts in the specified column.
    """
    value_and_count = {
        distinct_item[col_expr.display_str()]: table.where(
            col_expr == distinct_item[col_expr.display_str()]
        ).count()
        for distinct_item in table.select(col_expr).distinct().collect()
    }

    return dict(sorted(value_and_count.items()))


def get_column_distinct_ratios(table: Table, col_expr: Expr) -> dict[str, float]:
    """Get the ratios of distinct values in a specified column of a PixelTable table.

    Args:
        table: The PixelTable table.
        col_expr: The column expression to analyze.

    Returns:
        A dictionary mapping distinct values to their ratios in the specified column.
    """
    value_and_count = get_distinct_value_and_count_in_column(table, col_expr)
    ratios = get_ratios_for_counts(list(value_and_count.values()))

    return {value: ratio for value, ratio in zip(value_and_count.keys(), ratios)}


def get_sample_row_from_idx(
    table: Table,
    idx: int = 0,
    idx_key: str = "idx",
    collate_fn: Callable | None = None,
    expected_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Get a sample row from a PixelTable table.

    Args:
        table: The PixelTable table.
        idx: The index of the row to retrieve.
        idx_key: The name of the column representing the index in the table.
        collate_fn: An optional collate function to apply to the sample.
        expected_keys: An optional list of expected keys in the sample.

    Returns:
        A dictionary representing a sample row from the table.

    Raises:
        ValueError: If no sample is found at the specified index.
        ValueError: If multiple samples are found at the specified index.
        ValueError: If the sample is missing any of the `expected_keys`.
    """
    idx_col = get_expr_from_column_name(table, idx_key)
    sample_list = list(table.where(idx_col == idx).collect())

    if not sample_list:
        raise ValueError(f"No sample found at the index {idx}.")

    if len(sample_list) > 1:
        raise ValueError("Multiple samples found at the specified index.")

    sample = sample_list[0]
    if expected_keys is not None:
        not_present_keys = [key for key in expected_keys if key not in sample]
        if len(not_present_keys) > 0:
            raise ValueError(f"Sample is missing expected keys: {not_present_keys}")

    if collate_fn:
        sample = collate_fn([sample])

    return sample


def sample_indices_for_vectors(table: Table, idx_vectors: list[int]) -> torch.Tensor:
    """Return sample ids in the same order as `idx_vectors`.

    Args:
        table: Table whose `idx` and `idx_vector` columns associate each vector
            with its source sample.
        idx_vectors: Vector ids in the row order of the vectors about to be scored.

    Returns:
        An int64 tensor shaped `(len(idx_vectors),)`.

    Raises:
        ValueError: If the table has no sample idx for a vector id.
    """
    rows = (
        table.where(table.idx_vector.isin(idx_vectors))
        .select(table.idx_vector, table.idx)
        .collect()
    )
    idx_by_vector = {int(row["idx_vector"]): int(row["idx"]) for row in rows}
    missing = [idx for idx in idx_vectors if idx not in idx_by_vector]
    if missing:
        raise ValueError(
            f"Weighing table is missing sample idx for vector indices {missing}."
        )
    return torch.tensor([idx_by_vector[idx] for idx in idx_vectors], dtype=torch.long)


def count_computed_elements(table: Table, col_expr: Expr, idx_col: Expr) -> int:
    """Count the distinct samples that already have a computed element in a table.

    A sample counts as computed when its `col_expr` value is set, the same rule the
    sequential describe and vectorize steps use to skip samples when resuming. Distinct
    `idx_col` values are counted, so a sample stored as several rows (e.g. one per vector)
    is counted once.

    Args:
        table: The PixelTable table holding the results.
        col_expr: Expression of the column holding the computed element.
        idx_col: Expression of the column holding the sample index.

    Returns:
        The number of distinct samples with a computed element.
    """
    return (
        table.where(col_expr != None)  # noqa: E711
        .select(idx_col)
        .distinct()
        .count()
    )


def get_input_identity(data: UniqueDataset | Table) -> tuple[str, str]:
    """Return the identifier and type recorded for a doer's input.

    Args:
        data: An identified PyTorch dataset or a PixelTable table.

    Returns:
        The caller's dataset identifier and dataset class name, or the table
        identifier with its version and the type name `pixeltable.Table`.

    Raises:
        ValueError: If the input is neither a `UniqueDataset` nor a `Table`.
    """
    if isinstance(data, UniqueDataset):
        return data.dataset_id, type(data.dataset).__name__
    if isinstance(data, Table):
        return f"{data._id}_{data.get_metadata()['version']}", "pixeltable.Table"
    raise ValueError(
        f"Expected `UniqueDataset` or `Table`, got {type(data).__name__}. "
        "Wrap dataset inputs in `UniqueDataset` with a stable identifier."
    )


def _validate_goldener_entry(
    entry: Any, expected: dict[str, str], table_path: str, doer_id: str
) -> None:
    if not isinstance(entry, dict):
        raise ValueError(f"Table at {table_path} has invalid metadata for {doer_id}.")
    stored_id = entry.get("input_id")
    stored_type = entry.get("input_type")
    if not isinstance(stored_id, str) or not stored_id:
        raise ValueError(
            f"Table at {table_path} has no stored input identifier for {doer_id}."
        )
    if not isinstance(stored_type, str) or not stored_type:
        raise ValueError(
            f"Table at {table_path} has no stored input type for {doer_id}."
        )

    input_id, input_type = expected["input_id"], expected["input_type"]
    same_id = stored_id == input_id
    if input_type == "pixeltable.Table" and stored_type in ("Table", input_type):
        same_id = stored_id.rsplit("_", 1)[0] == input_id.rsplit("_", 1)[0]
        stored_type = input_type
    if stored_type != input_type or not same_id:
        raise ValueError(
            f"Table at {table_path} was created from input {stored_id!r} "
            f"(type {stored_type!r}), not input {input_id!r} (type {input_type!r})."
        )
    if "output_key" in entry and entry["output_key"] != expected["output_key"]:
        raise ValueError(
            f"Table at {table_path} already records output column "
            f"{entry['output_key']!r} for {doer_id}."
        )


def _register_goldener_metadata(
    table: Table,
    table_path: str,
    doer_id: str,
    entry: dict[str, str],
    kept_columns: set[str],
) -> None:
    """Validate or add a doer's entry while preserving existing table metadata."""

    @retry_loop(tbl=table._tbl_version_path, for_write=True)
    def register() -> None:
        handle = table._tbl_version_path.tbl_version
        if handle is None or handle.is_snapshot:
            raise ValueError(f"Table at {table_path} must be writable.")
        version = handle.get()
        metadata = version.custom_metadata
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Table at {table_path} must have object custom metadata.")
        entries = metadata.get("goldener", {})
        if not isinstance(entries, dict):
            raise ValueError(f"Table at {table_path} has invalid Goldener metadata.")

        output_key = entry["output_key"]
        other_outputs = {
            column
            for key, other in entries.items()
            if key != doer_id
            and isinstance(other, dict)
            and isinstance(column := other.get("output_key"), str)
        }
        if kept_columns & other_outputs or output_key in other_outputs:
            raise ValueError(
                f"Table at {table_path} has result columns registered to another doer "
                "that overlap this doer's output or kept columns."
            )

        if doer_id in entries:
            current = entries[doer_id]
            _validate_goldener_entry(current, entry, table_path, doer_id)
            if "output_key" in current:
                return
            entry_to_store = {**current, "output_key": output_key}
        else:
            if output_key in table.columns():
                output = get_expr_from_column_name(table, output_key)
                if table.where(output != None).count():  # noqa: E711
                    raise ValueError(
                        f"Table at {table_path} has results in {output_key!r} "
                        "without Goldener metadata for this doer."
                    )
            entry_to_store = entry

        # PixelTable 0.5.20 exposes table metadata at creation but has no public
        # setter. Persist the change as a schema version under its catalog lock.
        version.schema_version_md.custom_metadata = {
            **metadata,
            "goldener": {**entries, doer_id: entry_to_store},
        }
        version._create_schema_version()

    register()


def _write_goldener_results(
    table: Table, rows: list[dict[str, Any]], output_key: str, primary_key: str
) -> None:
    """Persist a batch while allocating vector IDs under the table's write lock."""

    @retry_loop(tbl=table._tbl_version_path, for_write=True, lock_mutable_tree=True)
    def write() -> None:
        output = get_expr_from_column_name(table, output_key)
        input_indices = {row["idx"] for row in rows}
        completed = {
            row["idx"]
            for row in table.where((output != None) & table.idx.isin(input_indices))  # noqa: E711
            .select(table.idx)
            .distinct()
            .collect()
        }
        pending = [row for row in rows if row["idx"] not in completed]
        if not pending:
            return
        if primary_key == "idx_vector":
            first_index = (
                get_max_value_in_column(table, table.idx_vector) + 1
                if table.count()
                else 0
            )
            pending = [
                {**row, "idx_vector": first_index + offset}
                for offset, row in enumerate(pending)
            ]
        table.batch_update(pending, if_not_exists="insert")

    write()


def get_valid_table(
    table: Table | str,
    minimal_schema: dict[str, type],
    primary_key: str | None = None,
    custom_metadata: dict[str, Any] | None = None,
) -> Table:
    """Check the required column names of a table or create it from the schema.

    Args:
        table: An existing PixelTable table or the path at which to create one.
        minimal_schema: A dictionary representing the minimal expected schema
            (keys are column names, values are expected types).
        primary_key: Optional primary key column of a newly created table.
        custom_metadata: Optional metadata attached when creating the table.

    Returns:
        The existing or newly created PixelTable table.

    Raises:
        ValueError: If the existing table is missing required columns.
    """

    if isinstance(table, Table):
        table_columns = set(table.columns())
        expected_columns = set(minimal_schema.keys())

        if missing := expected_columns.difference(table_columns):
            raise ValueError(f"The table is missing required keys: {missing}")

    else:
        create_pxt_dirs_for_path(table)
        created_table = pxt.create_table(
            table,
            schema=minimal_schema,
            primary_key=primary_key,
            custom_metadata=custom_metadata,
        )
        assert isinstance(created_table, Table)
        table = created_table

    return table


def make_batch_ready_for_table(
    batch: dict[str, Any],
    to_insert: list[str],
    index_key: str = "idx",
) -> list[dict[str, Any]]:
    """Unwrap a batch of data into a list of data ready to be included in the table.

    Args:
        table: The PixelTable table to include the batch into.
        batch: A dictionary representing a batch of data (each key corresponds to stacked information).
        to_insert: A list of keys from the batch to insert or update in the table.
        index_key: The key in the batch that represents the index for matching rows in the table.

    Returns:
        A list of dictionaries, each representing a row to be inserted or updated in the table.
    Raises:
        ValueError: If the index key is not found in the batch or if it is included in the to_insert list.
    """
    to_insert_list = []
    for batch_idx, idx_value in enumerate(batch[index_key]):
        sample_idx = (
            idx_value.item() if isinstance(idx_value, torch.Tensor) else idx_value
        )

        to_insert_dict = {
            key: (
                (
                    batch[key][batch_idx].item()
                    if batch[key][batch_idx].numel() == 1
                    else batch[key][batch_idx].detach().cpu().numpy()
                )
                if isinstance(batch[key][batch_idx], torch.Tensor)
                else batch[key][batch_idx]
            )
            for key in to_insert
        }
        to_insert_list.append(
            {
                index_key: sample_idx,
            }
            | to_insert_dict
        )

    return to_insert_list


def get_pxt_table_primary_keys(table: Table) -> set[str]:
    """Get the primary key columns of a PixelTable table.

    Args:
        table: The PixelTable table.

    Returns:
        A set of primary key column names.
    """
    return set(
        col_name
        for col_name, col_dict in table.get_metadata()["columns"].items()
        if col_dict.get("is_primary_key", False)
    )


def check_pxt_table_has_primary_key(table: Table, cols: set[str]) -> None:
    """Check if some columns are defined as primary keys in the PixelTable table.

    Args:
        table: The PixelTable table.
        cols: A set of column names to check.

    Raises:
        ValueError: If any of the specified columns are not primary keys in the table.
    """
    primary_keys = get_pxt_table_primary_keys(table)
    if missing := cols.difference(primary_keys):
        raise ValueError(
            f"The table does not have all specified columns as primary keys, "
            f"missing: {missing}"
        )


def get_max_value_in_column(
    table: Table,
    col_expr: Expr,
) -> int:
    """Get the maximum value in a specified column of a PixelTable table.

    Args:
        table: The PixelTable table.
        col_expr: The column expression to analyze.

    Returns:
        The maximum value in the specified column.

    Raises:
        ValueError: If the maximum value is not an integer.
    """
    if table.count() == 0:
        raise ValueError("The table is empty")

    max_value = [row["max"] for row in table.select(pxtf.max(col_expr)).collect()][0]  # type: ignore[call-arg]

    if not isinstance(max_value, int):
        raise TypeError("The maximum value is not an integer.")

    return max_value


def get_chunk_view(
    table: Table,
) -> Table:
    """Get a view of the PixelTable table with only the chunk and idx_vector columns.

    Args:
        table: The PixelTable table to add a view from

    Returns:
        A PixelTable view containing an addition chunk column.
    """

    chunks_view = pxt.create_view(
        f"{table.get_metadata()['path']}_chunks",
        table,
        additional_columns={"chunk": pxt.Int},
        if_exists="ignore",
    )
    assert chunks_view is not None
    # the view can only have the "chunk" column as an additional column
    if set(chunks_view.columns()).difference(set(table.columns())) != {"chunk"}:
        raise ValueError(
            f"Chunk view {chunks_view.get_metadata()['path']} has unexpected columns: {chunks_view.columns()}"
        )

    assert chunks_view is not None
    return chunks_view


@pxt.udf
def assign_chunk(
    idx_vector: int, chunk: int | None, assignments: dict[str, int]
) -> int | None:
    """Replace assigned vectors' chunk values while retaining other populations."""
    return assignments.get(str(idx_vector), chunk)
