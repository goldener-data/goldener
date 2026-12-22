"""Description of the samples of a dataset with embeddings.

This is the first step of most of the Goldener pipelines. The `GoldDescriptor` iterates over a dataset in batches,
computes the embedding of the samples with a `goldener.embed.GoldEmbeddingTool` and stores the embeddings
locally. The description is idempotent: samples already described are not recomputed.

The resulting embeddings are the input of the vectorization step (`goldener.vectorize`).
"""

import math
import time
from itertools import islice
from logging import getLogger
from typing import Callable, Any

import torch

import pixeltable as pxt
from pixeltable import Error, Query
from pixeltable.catalog import Table
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from goldener.do import GoldDoerWithTable
from goldener.embed import GoldEmbeddingTool
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    count_computed_elements,
    get_expr_from_column_name,
    get_sample_row_from_idx,
    get_valid_table,
    make_batch_ready_for_table,
    check_pxt_table_has_primary_key,
    get_max_value_in_column,
)
from goldener.torch_utils import (
    collate_keeping_sequences_as_sequences,
    get_dataset_sample_dict,
)
from goldener.utils import validate_scalar, filter_batch_from_indices
from goldener.vectorize import (
    GoldTensorVectorizationTool,
    vectorize_and_unwrap_in_batch,
)

logger = getLogger(__name__)


class GoldDescriptor(GoldDoerWithTable):
    """Compute embeddings from dataset samples using a pretrained model.

    The GoldDescriptor processes a dataset or PixelTable table to compute embeddings using a
    `GoldEmbeddingTool`. The computed embeddings are stored in a local PixelTable table
    (specified by `table_path`) so that the description process is idempotent: calling the
    same operation multiple times will not duplicate or recompute embeddings that are already
    present in the table.

    Assuming all the data will not fit in memory, the dataset is processed in batches.
    All torch tensors will be converted to numpy arrays before saving.

    The description can operate in a sequential (single-process) mode or a
    distributed mode (not implemented). The table schema is created/validated automatically and will include
    minimal indexing columns (`idx`) required to link descriptions back to
    their originating samples.

    Attributes:
        table_path: Path to the PixelTable table where descriptions will be saved locally.
        embedder: GoldEmbeddingTool instance for embedding the data.
        vectorizer: Optional GoldTensorVectorizationTool to further vectorize the computed embeddings
            before storing them in the table.
        transform: Optional transformation to apply to the data before embedding computation if not already
            applied by the `collate_fn`.
        collate_fn: Optional function to collate dataset samples into batches composed of
            dictionaries with at least the key specified by `data_key` returning a PyTorch Tensor.
            If None, `collate_keeping_sequences_as_sequences` is used, which preserves sequence-valued
            fields as one sequence per sample. It should format
            the value at `data_key` in the format expected by the embedder.
        data_key: Key in the batch dictionary that contains the data to compute embeddings from. Default is "data".
        target_key: Key in the batch dictionary that contains the target/label information. Default is "target".
        label_key: Optional key for labels in the batch dictionary. Default is None.
        target_to_label: Optional mapping from target values to label strings. Default is None.
        exclude_full_zero_target: Whether to exclude samples with a target tensor containing
            only zeros (in case of multi target). Default is False.
        merge_multilabels: Whether to merge multiple labels into a single label. Default is False.
        exclude_labels: Optional set of label strings to exclude from vectorization. Default is None.
        description_key: Column name to store the computed embeddings in the PixelTable table. Default is "embeddings".
        force_fix_description: When True (default), the shape and dtype of the description are fixed in the
            column schema. When False, the spatial dimensions and type of the description
            can be different between rows.
        to_keep_schema: Optional dictionary defining additional columns to keep from the original dataset/table
            into the description table. The keys are the column names and the values are the PixelTable types.
        min_pxt_insert_size: Minimum number of rows to accumulate before inserting into PixelTable. Default is 100.
        batch_size: Batch size used when iterating over the data.
        num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
        allow_existing: If False, an error will be raised when the table already exists. Default is True.
        distribute: Whether to use distributed processing for embedding computation and table population. Not implemented yet. Default is False.
        drop_table: Whether to drop the description table after creating the dataset with descriptions. It is only applied
            when using `describe_in_dataset`. Default is False.
        device: Torch device to use for embedding computation. If None, it will use 'cuda' if available, otherwise 'cpu'.
        max_batches: Optional maximum number of batches to process. Useful for testing on a small subset of the dataset.
        estimation_time_batch_count: Number of initial batches used to estimate the total
            computation time. Default is 2.
    """

    def __init__(
        self,
        table_path: str,
        embedder: GoldEmbeddingTool,
        result_key: str = "embeddings",
        include_tensors_in_table: bool = False,
        vectorizer: GoldTensorVectorizationTool | None = None,
        transform: Callable | None = None,
        collate_fn: Callable | None = None,
        data_key: str = "data",
        target_key: str = "target",
        label_key: str | None = None,
        target_to_label: dict[tuple[int, ...], str] | None = None,
        exclude_full_zero_target: bool = False,
        merge_multilabels: bool = False,
        exclude_labels: set[str] | None = None,
        force_fix_description: bool = True,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        drop_table: bool = False,
        device: torch.device | None = None,
        max_batches: int | None = None,
        estimation_time_batch_count: int = 2,
    ):
        """Initialize the GoldDescriptor.

        Args:
            table_path: Path to the PixelTable table where descriptions will be saved.
            embedder: GoldEmbeddingTool instance for embedding data.
            vectorizer: Optional GoldTensorVectorizationTool to further vectorize the computed embeddings.
            transform: Optional transformation to apply before embedding computation.
            collate_fn: Optional function to collate dataset samples into batches.
                If None, `collate_keeping_sequences_as_sequences` is used.
            data_key: Key in the batch dictionary containing the data. Defaults to "data".
            target_key: Key in the batch dictionary containing the target/label. Defaults to "target".
            label_key: Optional key for labels in the batch dictionary. Default is None.
            target_to_label: Optional mapping from target values to label strings. Default is None.
            exclude_full_zero_target: Whether to exclude samples with a target tensor containing
                only zeros (in case of multi target). Default is False.
            merge_multilabels: Whether to merge multiple labels into a single label. Default is False.
            exclude_labels: Optional set of label strings to exclude from vectorization. Default is None.
            result_key: Key for storing computed embeddings. Defaults to "embeddings".
            force_fix_description: When True (default), the shape and dtype of the description are fixed in
                the column schema. When False, the spatial dimensions and type can differ between rows. Defaults to True.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Minimum number of rows to accumulate before inserting into PixelTable. Defaults to 100.
            batch_size: Batch size used when iterating over the data.
            num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
            allow_existing: Whether to allow using an existing table. Defaults to True.
            distribute: Whether to use distributed processing. Defaults to False.
            drop_table: Whether to drop the table after dataset creation. Defaults to False.
            device: Torch device for embedding computation. Auto-detected if None.
            max_batches: Optional maximum number of batches to process.
            estimation_time_batch_count: Number of initial batches used to estimate the total
                computation time. Defaults to 2.

        Raises:
            NotImplementedError: If `distribute` is True.
            ValueError: If `estimation_time_batch_count` is not a positive integer.
            ValueError: If a customizable key uses `idx` or `idx_vector`, collides
                with an identity column, or shares its value with another key, or
                if `to_keep_schema` uses one of those columns (see `GoldDoerWithTable`).
                `idx_vector` is in `_RESERVED_KEYS` and is merged with the schema
                keys, so it raises the identity-column error even though
                `_MINIMAL_SCHEMA` lists only `idx`. The table gains an
                `idx_vector` column only when a vectorizer is set.
        """
        self.embedder = embedder
        self.vectorizer = vectorizer
        self.transform = transform
        self.data_key = data_key
        self.target_key = target_key
        self.target_to_label = target_to_label
        self.exclude_full_zero_target = exclude_full_zero_target
        self.merge_multilabels = merge_multilabels
        self.exclude_labels = exclude_labels
        self.description_key = result_key
        self.force_fix_description = force_fix_description

        if distribute:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldDescriptor."
            )
        self._distribute = distribute

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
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
            estimation_time_batch_count=estimation_time_batch_count,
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
                "Distributed processing is not implemented for GoldDescriptor."
            )
        self._distribute = value

    @property
    def primary_index_key(self) -> str:
        """Return the primary index key used in the intermediary table.

        This key is used to uniquely identify rows in the intermediary table.
        It can be customized by subclasses if needed.
        """
        return (
            self._PRIMARY_INDEX_KEY
            if self.vectorizer is None
            else "idx_vector"
        )

    @property
    def minimal_gold_schema(self) -> dict[str, type]:
        """Return the minimal gold schema not including keys customizable for the doer.

        It can be customized by subclasses if needed.
        """
        return (
            self._MINIMAL_GOLD_SCHEMA
            if self.vectorizer is None
            else self._MINIMAL_GOLD_SCHEMA | {"idx_vector": pxt.Required[pxt.Int]}
        )

    @property
    def tensors_specification(self) -> dict[str, int | None]:
        """Return a dictionary mapping tensor keys with their expected dimension in a batch.

        Each key corresponds to a tensor in the input data, and the value
        is the number of dimensions expected for that tensor in a batch.
        If the value is None, the tensor can have any number of dimensions.
        """


        return {
            self.target_key: None,
        }

    def describe_in_dataset(
        self,
        to_describe: Dataset | Table,
        restrict_to: set[int] | None = None,
    ) -> GoldPxtTorchDataset:
        """Compute embeddings from samples and return results as a GoldPxtTorchDataset.

        The description process computes embeddings from the data using the provided embedder
        and stores them in a PixelTable table specified by `table_path`. The computed embeddings
        will be stored in the column specified by `description_key`.

        This is a convenience wrapper that runs `describe_in_table` to populate
        (or resume populating) the PixelTable table, then wraps the table into a
        `GoldPxtTorchDataset` for downstream consumption. If `drop_table` is True,
        the table will be removed after the dataset is created.

        Args:
            to_describe: Dataset or Table to be described. If a Dataset is provided, each item should be a
                dictionary with at least the key specified by `data_key` after applying the collate_fn.
                If a Table is provided,
                it should contain both 'idx' and `data_key` columns.
            restrict_to: Optional set of sample indices (`idx`) to restrict the
                description to. If provided, only the selected samples will be described.

        Returns:
            A GoldPxtTorchDataset containing at least the computed embeddings in the `description_key` key
                and an `idx` key as well.
        """

        description_table = self.describe_in_table(
            to_describe,
            restrict_to=restrict_to,
        )

        description_dataset = GoldPxtTorchDataset(description_table, keep_cache=True)

        if self.drop_table:
            pxt.drop_table(description_table)

        return description_dataset

    def describe_in_table(
        self,
        to_describe: Dataset | Table,
        restrict_to: set[int] | None = None,
    ) -> Table:
        """Compute embeddings from samples and store results in a PixelTable table.

        The description process computes embeddings from the data using the provided embedder
        and stores them in a PixelTable table specified by `table_path`. The computed embeddings
        will be stored in the column specified by `description_key`.

        This method is idempotent (i.e., failure proof), meaning that if it is called
        multiple times on the same dataset or table, it will not duplicate or recompute the descriptions
        already present in the PixelTable table.

        Args:
            to_describe: Dataset or Table to be described. If a Dataset is provided, each item should be a
                dictionary with at least the key specified by `data_key` after applying the collate_fn.
                If a Table is provided,
                it should contain both 'idx' and `data_key` columns.
            restrict_to: Optional set of sample indices (`idx`) to restrict the
                description to. If provided, only the selected samples will be described.

        Returns:
            A PixelTable Table containing at least the computed embeddings in the `description_key` column
                and an `idx` column as well.

        Raises:
            ValueError: If `allow_existing` is False and the table at `table_path` already exists,
                or if an existing description table does not have the expected primary key.
        """

        to_describe_dataset, description_table = super()._get_intermediary_table_and_source_dataset(
            to_describe,
            restrict_to=restrict_to,
            restriction_idx_key="idx",
        )
        if to_describe_dataset is None:
            return description_table

        if self.distribute:
            description_table = self._distributed_describe(
                description_table, to_describe_dataset, restrict_to=restrict_to
            )
        else:
            self._insert_source_data_in_intermediary_table(
                to_describe_dataset,
                description_table,
                restrict_to=restrict_to,
                restriction_idx_key="idx",
            )

        logger.info(
            f"Description table populated {description_table.count()} rows at {self.table_path}"
        )

        return description_table

    def _distributed_describe(
        self,
        description_table: Table,
        to_describe_dataset: Dataset,
        restrict_to: set[int] | None = None,
    ) -> Table:
        """Run distributed description process (not implemented).

        Args:
            description_table: The table to store descriptions.
            to_describe_dataset: The dataset to describe.
            restrict_to: Optional set of sample indices to restrict to.

        Returns:
            The populated description table.

        Raises:
            NotImplementedError: Always raised as distributed mode is not yet implemented.
        """
        raise NotImplementedError("Distributed description is not implemented yet.")

    def _compute_from_batch(self, batch: dict[str, Any], start_idx: int) -> tuple[dict[str, Any], int]:
        batch_data = batch[self.data_key]
        if self.transform is not None:
            batch_data = self.transform(batch_data)

        batch[self.description_key] = self.embedder.embed_and_fuse(
            batch_data.to(device=self.device)
        )

        if self.vectorizer is not None:
            batch = vectorize_and_unwrap_in_batch(
                batch=batch,
                vectorizer=self.vectorizer,
                data_key=self.description_key,
                vectorized_key=self.description_key,
                target_key=self.target_key,
                to_keep=list(self.required_intermediary_keys),
                starts=start_idx,
                label_key=self.label_key,
                target_to_label=self.target_to_label,
                merge_multilabels=self.merge_multilabels,
                exclude_full_zero_target=self.exclude_full_zero_target,
                exclude_labels=self.exclude_labels,
            )

            # when vectorizer is used, the idx_vector column is added to the batch,
            # so we need to update the start_idx accordingly
            start_idx = max(batch["idx_vector"]) + 1
        
        return batch, start_idx

