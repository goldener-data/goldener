"""Vectorization of the embeddings into 2D tensors of vectors.

An embedding is a tensor of at least 3 dimensions (batch, channels and e.g. tokens or pixels). The algorithms of Goldener work on
2D tensors of vectors, so the embeddings are flattened into vectors and, optionally, some of these vectors are
filtered out (e.g. keeping only the vectors of a region of interest given by a target).

- `GoldTensorVectorizationTool` transforms a tensor into vectors, using `Filter2DWithCount` and `FilterLocation`
  to filter them, and returns a `Vectorized` object keeping track of the sample of each vector.
- `GoldVectorizer` applies the vectorization on a whole dataset in batches and stores the vectors locally,
  without recomputing already vectorized samples.

The vectors are the input of the clustering (`goldener.clusterize`) and selection (`goldener.select`) steps.
"""

from dataclasses import dataclass
from functools import partial
from logging import getLogger

from torch.utils.data import RandomSampler, Dataset
from typing_extensions import assert_never
from typing import Callable, Any

from enum import Enum
import torch
from torch import Generator

import pixeltable as pxt
from pixeltable.catalog import Table

from goldener.do import GoldDoerWithTable
from goldener.embed import EmbeddingFusionStrategy, GoldEmbeddingFusionTool
from goldener.select import GoldSelectionTool
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
)
from goldener.torch_utils import (
    make_2d_tensor,
)
from goldener.utils import (
    ValidateBatchedTensorOptions,
    check_x_and_y_shapes,
    transform_batch_from_multiple_to_binarized_targets,
    transform_batch_from_multilabel_to_independent_labels,
)

logger = getLogger(__name__)


class FilterLocation(Enum):
    """Enum defining filter location strategies for filtering 2D tensor rows.

    START: Filter from the start of the tensor.
    END: Filter from the end of the tensor.
    RANDOM: Filter randomly from the tensor.
    """

    START = "start"
    END = "end"
    RANDOM = "random"


class Filter2DWithCount:
    """Filter 2D tensor rows based on specified criteria.

    Attributes:
        _filter_location: Location to filter from (start, end, random).
        _filter_count: Number of rows to filter.
        _keep: Whether to keep or remove the filtered rows.
        _generator: Random number generator used for random filtering, if provided.
        _random_sampler: Sampler for random filtering.
    """

    def __init__(
        self,
        filter_count: int = 1,
        filter_location: FilterLocation = FilterLocation.RANDOM,
        keep: bool = False,
        generator: Generator | None = None,
    ) -> None:
        """Initialize the Filter2DWithCount.

        Args:
            filter_count: Number of rows to filter.
            filter_location: Location to filter from (start, end, random).
            keep: Whether to keep or remove the filtered rows.
            generator: Random number generator for random filtering.

        Raises:
            ValueError: If `filter_count` is not greater than 0.
        """
        if filter_count <= 0:
            raise ValueError("filter_count must be greater than 0")

        self._filter_location = filter_location
        self._filter_count = filter_count
        self._keep = keep
        self._generator = generator

        if self._filter_location == FilterLocation.RANDOM:
            self._reset_random_sampler()

    @property
    def is_random(self) -> bool:
        """Check if the filter is random.

        Returns:
            True if the filter uses random sampling, False otherwise.
        """
        return self._filter_location is FilterLocation.RANDOM

    @property
    def is_keeping(self) -> bool:
        """Check if the filter is set to keep the filtered rows.

        Returns:
            True if the filter is set to keep the filtered rows, False if it is set to remove them.
        """
        return self._keep

    @property
    def filter_count(self) -> int:
        """Get the number of rows to filter.

        Returns:
            The number of rows that the filter is set to filter.
        """
        return self._filter_count

    @property
    def generator_state(self) -> torch.Tensor | None:
        """Return the state of the random generator.

        Returns:
            The generator state when this is a random filter with a generator,
            otherwise None.
        """
        if not self.is_random or self._generator is None:
            return None
        return self._generator.get_state().clone()

    def update_generator_state(self, state: torch.Tensor) -> None:
        """Set the random generator state and recreate the sampler.

        Does nothing when the filter is not random.

        Args:
            state: Generator state, as returned by `generator_state`.
        """
        if not self.is_random:
            return

        if self._generator is None:
            self._generator = Generator()
        self._generator.set_state(state)
        self._reset_random_sampler()

    def filter(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Filter a single 2D tensor.

        Args:
            x: Input 2D tensor to filter.

        Returns:
            Filtered tensor.
        """
        return self.filter_tensors({"x": x})["x"]

    def filter_tensors(
        self,
        x: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Filter the input tensor or dictionary of tensors.

        Args:
            x: Input 2D tensor or dictionary of 2D tensors to filter. In case of a dictionary,
            all tensors must have the same number of rows and this number must be greater than filter_count.

        Returns:
            Filtered tensor or dictionary of tensors. If the batch size is less than filter_count,
            the input is returned unchanged.

        Raises:
            ValueError: If input tensors do not have the same batch size or are not 2 dimensional.
        """
        first_tensor = next(iter(x.values()))
        batch_size = first_tensor.shape[0]
        for tensor in x.values():
            if tensor.ndim != 2:
                raise ValueError(
                    "All input tensors must be 2D to filter them with Filter2DWithCount."
                )

            if tensor.shape[0] != batch_size:
                raise ValueError(
                    "All input tensors must have the same batch size to filter them with Filter2DWithCount."
                )

        if batch_size < self._filter_count:
            return x

        if self._filter_location is FilterLocation.START:
            return self._start_filter(x)

        elif self._filter_location is FilterLocation.END:
            return self._end_filter(x)

        elif self._filter_location is FilterLocation.RANDOM:
            return self._random_filter(x)

        else:
            assert_never(self._filter_location)

    def _start_filter(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Filter rows from the start of tensors."""
        return (
            {k: v[: self._filter_count] for k, v in x.items()}
            if self._keep
            else {k: v[self._filter_count :] for k, v in x.items()}
        )

    def _end_filter(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Filter rows from the end of tensors."""
        return (
            {k: v[-self._filter_count :] for k, v in x.items()}
            if self._keep
            else {k: v[: -self._filter_count] for k, v in x.items()}
        )

    def _reset_random_sampler(self) -> None:
        """Recreate the random sampler bound to the current generator."""
        self._random_sampler = partial(
            RandomSampler,
            replacement=False,
            num_samples=self._filter_count,
            generator=self._generator,
        )

    def _random_filter(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Filter rows randomly from tensors."""
        first_value = next(iter(x.values()))
        indices = list(self._random_sampler(range(len(first_value))))
        if self._keep:
            return {k: v[indices] for k, v in x.items()}
        else:
            mask = torch.ones(len(first_value), dtype=torch.bool)
            mask[indices] = 0
            return {k: v[mask.bool(), :] for k, v in x.items()}


@dataclass
class Vectorized:
    """Dataclass to hold vectorized tensors and the corresponding batch indices.

    Attributes:
        vectors: 2D tensor of vectorized data.
        batch_indices: 1D tensor containing information about the origin of each vector.
    """

    vectors: torch.Tensor
    batch_indices: torch.Tensor


class GoldTensorVectorizationTool:
    """Transform input as 2D tensor and filter based on target tensor.

    Attributes:
        keep: Filter2DWithCount instance to keep specific rows in the input `x` of `filter`.
        remove: Filter2DWithCount instance to remove specific rows in the input `x` of `filter`.
        random: Random Filter2DWithCount instance to randomly filter vectors after
        applying `keep`, `remove` and the target `y` on the input `x` of filter.
        fusion_strategy: Optional strategy to fuse vectors when more than 1 vector is kept
            for a sample after all filtering steps.
        transform_y: Optional callable to transform the target tensor before transforming it to 2D.
        channel_pos: position of the channel dimension in the input tensor to vectorize.
        in_selection_tool: Optional smart selection tool applied after all other input filters.
        in_selection_size: Number or fraction of vectors to keep with `in_selection_tool`.
    """

    def __init__(
        self,
        keep: Filter2DWithCount | None = None,
        remove: Filter2DWithCount | None = None,
        random: Filter2DWithCount | None = None,
        fusion_strategy: EmbeddingFusionStrategy | None = None,
        transform_y: Callable[[torch.Tensor], torch.Tensor] | None = None,
        channel_pos: int = 1,
        in_selection_tool: GoldSelectionTool | None = None,
        in_selection_size: int | float = 1.0,
    ) -> None:
        """Initialize the GoldTensorVectorizationTool.

        Args:
            keep: Optional filter to keep specific rows in the input.
            remove: Optional filter to remove specific rows from the input.
            random: Optional random filter to apply after keep/remove filters.
            fusion_strategy: Optional strategy to fuse vectors when more than 1 vector is kept
                for a sample after all filtering steps.
            transform_y: Optional transformation to apply to the target tensor.
            channel_pos: Position of the channel dimension in the input tensor. Defaults to 1.
            in_selection_tool: Optional selection tool to choose the most useful remaining vectors.
            in_selection_size: Number or fraction of vectors for `in_selection_tool` to keep.

        Raises:
            ValueError: If keep/remove filters are random or have the wrong keep
                setting, the random filter is not random and keeping, the selection
                size is not positive (or exceeds 1 for a float), or fusion uses CONCAT.
        """
        self.transform_y = transform_y
        self.channel_pos = channel_pos

        if keep is not None:
            if keep.is_random:
                raise ValueError("The 'keep' filter cannot be random.")

            if not keep.is_keeping:
                raise ValueError(
                    "The 'keep' filter must be set to keep the filtered rows."
                )
        self.keep = keep

        if remove is not None:
            if remove.is_random:
                raise ValueError("The 'remove' filter cannot be random.")

            if remove.is_keeping:
                raise ValueError(
                    "The 'remove' filter must be set to remove the filtered rows."
                )
        self.remove = remove

        if random is not None:
            if not random.is_random:
                raise ValueError("The 'random' filter must be random.")

            if not random.is_keeping:
                raise ValueError(
                    "The 'random' filter must be set to keep the filtered rows."
                )

        self.random = random

        if isinstance(in_selection_size, float):
            if not 0 < in_selection_size <= 1:
                raise ValueError(
                    "'in_selection_size' must be between 0 and 1 included when provided as a float."
                )
        elif in_selection_size <= 0:
            raise ValueError("'in_selection_size' must be greater than 0.")
        self.in_selection_tool = in_selection_tool
        self.in_selection_size = in_selection_size

        if (
            fusion_strategy is not None
            and fusion_strategy is EmbeddingFusionStrategy.CONCAT
        ):
            raise ValueError(
                "The CONCAT fusion strategy is not supported in GoldTensorVectorizationTool because "
                "it does not preserve the original vector size"
            )
        self.fusion_strategy = fusion_strategy

    def vectorize(
        self,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
    ) -> Vectorized:
        """Vectorize input tensor and filter based on target tensor.

        If y is not provided, only filtering and vectorization are performed.
        If y is provided, it is used to filter the vectorized x tensor, only if at least
        1 vector location is non zero in the target.

        Args:
            x: Input tensor with at least three dimensions, including batch and
                feature dimensions. The feature axis is specified by channel_pos.
            y: Optional target tensor to filter the input tensor.

        Returns:
            Vectorized and filtered input tensor with the information
            about which element of the batch it corresponds to.

        Raises:
            ValueError: If x has fewer than three dimensions, or if x and y shapes
                are incompatible when target filtering is applied. See
                check_x_and_y_shapes for target-filtering shape constraints.
        """
        if x.ndim < 3:
            raise ValueError("Input tensor x to vectorize must be at least 3D.")

        if y is not None and self.transform_y is not None:
            y = self.transform_y(y)

        if self.channel_pos != 1:
            # Move channel dimension to position 1
            x = x.movedim(self.channel_pos, 1)

        filtered_x = []
        filtered_batch_info = []
        for idx_sample, x_sample in enumerate(x):
            x_sample = x_sample.unsqueeze(0)
            x_sample = make_2d_tensor(x_sample)

            x_sample = self._apply_filter(
                self.keep.filter if self.keep is not None else None, x_sample
            )
            x_sample = self._apply_filter(
                self.remove.filter if self.remove is not None else None, x_sample
            )

            if y is not None:
                y_sample = y[idx_sample].unsqueeze(0)
                if torch.any(y_sample > 0):
                    x_sample = self._filter_2d_tensors_from_y(x_sample, y_sample)

            if self.random is not None and len(x_sample) > self.random.filter_count:
                x_sample = self._apply_filter(self.random.filter, x_sample)

            if self.in_selection_tool is not None:
                selection_size = self.in_selection_size
                if isinstance(selection_size, float):
                    selection_size = max(1, int(len(x_sample) * selection_size))
                selected_indices = self.in_selection_tool.select(
                    x_sample, selection_size
                )
                x_sample = x_sample[selected_indices]

            if len(x_sample) > 1 and self.fusion_strategy is not None:
                x_sample = GoldEmbeddingFusionTool.fuse_tensors(
                    [s.unsqueeze(0) for s in x_sample], self.fusion_strategy
                )

            filtered_x.append(x_sample)
            filtered_batch_info.append(
                torch.full_like(x_sample[:, 0], idx_sample, dtype=torch.long)
            )

        return Vectorized(
            torch.cat(filtered_x, dim=0), torch.cat(filtered_batch_info, dim=0)
        )

    def _apply_filter(
        self,
        filter: Callable[[torch.Tensor], torch.Tensor] | None,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Apply a filter function to a tensor if provided.

        Args:
            filter: Optional filter function to apply.
            x: Input tensor.

        Returns:
            Filtered tensor, or original tensor if filter is None.
        """
        if filter is None:
            return x

        return filter(x)

    def _filter_2d_tensors_from_y(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        """Filter 2D tensor rows based on target tensor.

        When y is not the same batch size as x, it is expanded to match x's batch size.

        Args:
            x: Input 2D tensor to filter. It can be the output of `make_2d_tensor`.
            y: Target tensor to filter the input tensor. It is still in its raw configuration.
            The transform_y callable is applied to y before transforming it to a 2D tensor.

        Returns:
            Filtered input tensor.

        Raises:
            ValueError: If x and y shapes (after 2D transformation) are incompatible.
            See check_x_and_y_shapes for details.
            ValueError: If y tensor after transform contains only zeros.
        """
        y = make_2d_tensor(y)

        y_shape = y.shape
        x_shape = x.shape
        check_x_and_y_shapes(x_shape, y_shape)

        if (y == 0).all():
            raise ValueError(
                "The y tensor after transform must contain at least one "
                "non-zero value to select vectors from x."
            )

        return x[y.bool().squeeze(-1)]


class GoldVectorizer(GoldDoerWithTable):
    """Extract and flatten vectors from dataset samples and store results in a PixelTable table.

    Table rows or collated dictionaries must include a unique nonnegative integer
    `idx` per sample and finite floating-point embeddings under `data_key`. Batches
    need at least three axes including batch and channel. Targets are optional.

    The GoldVectorizer processes a dataset or PixelTable table to extract and flatten vectors using a
    `GoldTensorVectorizationTool`. The computed vectors are stored in a local PixelTable table
    (specified by `table_path`) so that the vectorization process is idempotent: calling the
    same operation multiple times will not duplicate or recompute vectors that are already
    present in the table.

    Assuming all the data will not fit in memory, the dataset is processed in batches.
    All torch tensors will be converted to numpy arrays before saving.

    The vectorization can operate in a sequential (single-process) mode or a
    distributed mode (not implemented). The table schema is created/validated automatically and will include
    minimal indexing columns (`idx`, `idx_vector`) required to link vectors back to
    their originating samples.

    Attributes:
        table_path: Path to the PixelTable table where vectorized outputs will be stored locally.
        vectorizer: GoldTensorVectorizationTool instance for transforming batched inputs into vectors.
        collate_fn: Optional function to collate dataset samples into batches composed of
            dictionaries with `idx` and the key specified by `data_key` returning a PyTorch Tensor.
            If None, `collate_keeping_sequences_as_sequences` is used, which preserves sequence-valued
            fields as one sequence per sample.
        data_key: Key in the batch dictionary that contains the data to vectorize. Default is "embeddings".
        target_key: Optional key in the batch dictionary containing the target used to filter vectors. Default is "target".
        result_key: Column name to store the resulting vectors in the PixelTable table. Default is "vectorized".
        label_key: Optional key for labels in the batch dictionary. Default is None.
        target_to_label: Optional mapping from target values to label strings. Default is None.
        merge_multilabels: Whether to merge multiple labels into a single label. Default is False.
        exclude_full_zero_target: Whether to exclude samples with a target tensor containing
            only zeros (in case of multi target). Default is False.
        exclude_labels: Optional set of label strings to exclude from vectorization. Default is None.
        to_keep_schema: Optional dictionary defining additional columns to keep from the original dataset/table
            into the vectorized table. The keys are the column names and the values are the PixelTable types.
        min_pxt_insert_size: Minimum number of rows to accumulate before inserting into the PixelTable table. Default is 100.
        batch_size: Batch size used when iterating over the data.
        num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
        allow_existing: If False, an error will be raised when the table already exists. Default is True.
        distribute: Whether to use distributed processing for vectorization and table population. Not implemented yet. Default is False.
        drop_table: Whether to drop the vectorized table after creating the dataset with vectorized outputs. It is only applied
            when using `vectorize_in_dataset`. Default is False.
        max_batches: Optional maximum number of batches to process. Useful for testing on a small subset of the dataset.
    """

    _PRIMARY_INDEX_KEY = "idx_vector"
    _RESULT_TYPE: type = pxt.Array

    def __init__(
        self,
        table_path: str,
        vectorizer: GoldTensorVectorizationTool,
        collate_fn: Callable | None = None,
        data_key: str = "embeddings",
        target_key: str = "target",
        result_key: str = "vectorized",
        label_key: str | None = None,
        target_to_label: dict[tuple[int, ...], str] | None = None,
        merge_multilabels: bool = False,
        exclude_labels: set[str] | None = None,
        exclude_full_zero_target: bool = False,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        drop_table: bool = False,
        max_batches: int | None = None,
        estimation_time_batch_count: int = 2,
    ) -> None:
        """Initialize the GoldVectorizer.

        Args:
            table_path: Path to the PixelTable table for storing vectors.
            vectorizer: GoldTensorVectorizationTool instance for transforming tensors.
            collate_fn: Optional collate function for preparing batches.
                If None, `collate_keeping_sequences_as_sequences` is used.
            data_key: Key for data in the batch dictionary. Defaults to "embeddings".
            target_key: Key for target in the batch dictionary. Defaults to "target".
            result_key: Column name for storing vectors. Defaults to "vectorized".
            label_key: Optional key for labels in the batch dictionary. Default is None.
            target_to_label: Optional mapping from target values to label strings. Default is None.
            merge_multilabels: Whether to merge multiple labels into a single label. Default is False.
            exclude_labels: Optional set of label strings to exclude from vectorization. Default is None.
            exclude_full_zero_target: Whether to exclude samples with a target tensor containing
                only zeros (in case of multi target). Default is False.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Minimum number of rows to accumulate before inserting into the PixelTable table. Default is 100.
            batch_size: Batch size used when iterating over the data.
            num_workers: Number of workers for the PyTorch DataLoader during iteration on data.
            allow_existing: Whether to allow using an existing table. Defaults to True.
            distribute: Whether to use distributed processing. Defaults to False.
            drop_table: Whether to drop the table after dataset creation. Defaults to False.
            max_batches: Optional maximum number of batches to process.
            estimation_time_batch_count: Number of initial batches used to estimate the total
                computation time. Defaults to 2.

        Raises:
            NotImplementedError: If `distribute` is True.
            ValueError: If `estimation_time_batch_count` is not a positive integer.
            ValueError: If a customizable key uses `idx` or `idx_vector`, collides
                with an identity column, or shares its value with another key, or
                if `to_keep_schema` uses one of those columns (see `GoldDoerWithTable`).
        """
        self.vectorizer = vectorizer
        self.data_key = data_key
        self.target_key = target_key
        self.target_to_label = target_to_label
        self.exclude_labels = exclude_labels
        self.exclude_full_zero_target = exclude_full_zero_target
        self.merge_multilabels = merge_multilabels
        if distribute:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldVectorizer."
            )
        self._distribute = distribute
        super().__init__(
            result_key=result_key,
            estimation_time_batch_count=estimation_time_batch_count,
            allow_existing=allow_existing,
            drop_table=drop_table,
            max_batches=max_batches,
            collate_fn=collate_fn,
            to_keep_schema=to_keep_schema,
            min_pxt_insert_size=min_pxt_insert_size,
            batch_size=batch_size,
            num_workers=num_workers,
            table_path=table_path,
            label_key=label_key,
        )

    @property
    def tensors_specification(self) -> dict[str, ValidateBatchedTensorOptions]:
        """Require embeddings of variable rank. Targets are optional."""
        return {self.data_key: ValidateBatchedTensorOptions()}

    @property
    def minimal_gold_schema(self) -> dict[str, type]:
        """Add a generated ID to each output vector."""
        return self._MINIMAL_SOURCE_GOLD_SCHEMA | {"idx_vector": pxt.Required[pxt.Int]}

    def _compute_from_batch(
        self, batch: dict[str, Any], start_idx: int
    ) -> tuple[dict[str, Any], int]:
        """Expand samples into vector rows and return the next free vector ID."""
        to_keep_keys = list(
            self.required_intermediary_keys - {"idx", "idx_vector", self.result_key}
        )
        batch = vectorize_and_unwrap_in_batch(
            batch=batch,
            vectorizer=self.vectorizer,
            data_key=self.data_key,
            vectorized_key=self.result_key,
            target_key=self.target_key,
            to_keep=to_keep_keys,
            starts=start_idx,
            target_to_label=self.target_to_label,
            merge_multilabels=self.merge_multilabels,
            label_key=self.label_key,
            exclude_full_zero_target=self.exclude_full_zero_target,
            exclude_labels=self.exclude_labels,
        )

        if not batch:
            return {}, start_idx

        start_idx = max(batch["idx_vector"]) + 1

        return batch, start_idx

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
                "Distributed processing is not implemented for GoldVectorizer."
            )
        self._distribute = value

    def vectorize_in_dataset(
        self,
        to_vectorize: Dataset | Table,
        restrict_to: set[int] | None = None,
    ) -> GoldPxtTorchDataset:
        """Extract and flatten vectors from samples and return results as a GoldPxtTorchDataset.

        The vectorization process extracts and flattens vectors from the provided dataset or table
        using the `GoldTensorVectorizationTool` instance and stores them in a PixelTable table specified by `table_path`.
        The resulting vectors are stored in the column specified by `result_key`.

        This is a convenience wrapper that runs `vectorize_in_table` to populate
        (or resume populating) the PixelTable table, then wraps the table into a
        `GoldPxtTorchDataset` for downstream consumption. If `drop_table` is True,
        the table will be removed after the dataset is created.

        Args:
            to_vectorize: Dataset or Table to be vectorized. If a Dataset is provided, each item should be a
                dictionary with `idx` and the key specified by `data_key` after applying the collate_fn.
                If a Table is provided,
                it should contain both 'idx' and `data_key` columns.
            restrict_to: Optional set of sample indices (`idx`) to restrict the
                vectorization to. If provided, only the selected samples will be vectorized.

        Returns:
            A GoldPxtTorchDataset containing at least the vectorized data in the `result_key` key
                and `idx` (index of the sample) and `idx_vector` (index of the vector) keys as well.
        """
        vectorized_table = self.vectorize_in_table(
            to_vectorize,
            restrict_to=restrict_to,
        )

        vectorized_dataset = GoldPxtTorchDataset(vectorized_table, keep_cache=True)

        if self.drop_table:
            pxt.drop_table(vectorized_table)

        return vectorized_dataset

    def vectorize_in_table(
        self,
        to_vectorize: Dataset | Table,
        restrict_to: set[int] | None = None,
    ) -> Table:
        """Extract and flatten vectors from samples and store results in a PixelTable table.

        The vectorization process extracts and flattens vectors from the provided dataset or table
        using the `GoldTensorVectorizationTool` instance and stores them in a PixelTable table specified by `table_path`.
        The resulting vectors are stored in the column specified by `result_key`.

        This method is idempotent (i.e., failure proof), meaning that if it is called
        multiple times on the same dataset or table, it will not duplicate or recompute the vectorization
        already present in the PixelTable table.

        Args:
            to_vectorize: Dataset or Table to be vectorized. If a Dataset is provided, each item should be a
                dictionary with `idx` and the key specified by `data_key` after applying the collate_fn.
                If a Table is provided,
                it should contain both 'idx' and `data_key` columns.
            restrict_to: Optional set of sample indices (`idx`) to restrict the
                vectorization to. If provided, only the selected samples will be vectorized.

        Returns:
            A PixelTable Table containing at least the vectorized data in the `result_key` column
                and `idx` (index of the sample) and `idx_vector` (index of the vector) columns as well.

        Raises:
            ValueError: If `allow_existing` is False and the table at `table_path` already exists,
                or if an existing vectorized table is missing the required `idx_vector` primary key.
        """

        return self.stage_source(
            to_vectorize, restrict_to=restrict_to, restriction_idx_key="idx"
        )

    def estimate_computation_time(self, dataset: Dataset | Table) -> float | None:
        """Estimate the remaining computation time for vectorizing a dataset.

        Times `self.estimation_time_batch_count` initial batches — including data loading,
        preprocessing, and vectorization — then extrapolates if the dataset's size is
        known. Samples already stored at `self.table_path` are excluded from the estimate.

        When the vectorizer includes a random filter, its generator state is restored
        afterwards so the timed batches do not change later vector selection.

        Args:
            dataset: Dataset or table to estimate the vectorization time for.

        Returns:
            The estimated remaining computation time in seconds, or None when no
                estimate is possible: an empty dataset returns None, and a dataset of
                unknown size returns None after logging its average time per batch.

        """
        random_filter = self.vectorizer.random
        generator_state = (
            random_filter.generator_state if random_filter is not None else None
        )
        try:
            return super().estimate_computation_time(dataset)
        finally:
            if random_filter is not None and generator_state is not None:
                random_filter.update_generator_state(generator_state)


def unwrap_vectors_in_batch(
    vectorized: Vectorized,
    vectorized_key: str,
    batch: dict[str, Any],
    starts: int = 0,
    to_keep: list[str] | None = None,
    label_key: str | None = None,
    exclude_labels: set[str] | None = None,
) -> dict[str, Any]:
    """Unwrap vectorized output into individual rows for table insertion.

    This converts the Vectorized dataclass (which contains batched vectors
    and their batch indices) into a dictionary format suitable for inserting into the
    PixelTable table, with one entry per vector.

    Args:
        vectorized: Vectorized output containing vectors and batch indices.
        vectorized_key: Key under which to store the vectors in the output dictionary.
        batch: Original batch dictionary with metadata.
        starts: Starting index for assigning new `idx_vector` values.
        to_keep: Optional list of additional keys to preserve from the batch.
        label_key: Optional key for labels in the batch dictionary. Default is None.
        exclude_labels: Optional set of label strings to exclude from vectorization. Default is None.

    Returns:
        Dictionary with unwrapped vectors and metadata, ready for table insertion.

    Raises:
        ValueError: If `exclude_labels` is provided but `label_key` is None.
    """
    if label_key is None and exclude_labels is not None:
        raise ValueError(
            "If exclude_labels is provided, label_key must also be provided."
        )

    new_batch: dict[str, Any] = {
        "idx": [],
        vectorized_key: [],
        "idx_vector": [],
    }
    if to_keep is not None:
        for key in to_keep:
            new_batch[key] = []

    sample_indices = [
        (idx_value.item() if isinstance(idx_value, torch.Tensor) else idx_value)
        for batch_idx, idx_value in enumerate(batch["idx"])
    ]

    check_label = label_key is not None and exclude_labels is not None
    vectorized_idx = vectorized.batch_indices
    for vec_idx, vector in enumerate(vectorized.vectors):
        batch_idx = vectorized_idx[vec_idx].item()
        assert isinstance(batch_idx, int)

        if check_label:
            label = batch[label_key][batch_idx]  # type: ignore[index]
            if label in exclude_labels:  # type: ignore[operator]
                continue

        new_batch[vectorized_key].append(vector)
        new_batch["idx_vector"].append(starts + vec_idx)
        new_batch["idx"].append(sample_indices[batch_idx])
        if to_keep is not None:
            for key in to_keep:
                new_batch[key].append(batch[key][batch_idx])

    if not new_batch["idx_vector"]:
        return {}

    return new_batch


def vectorize_and_unwrap_in_batch(
    batch: dict[str, Any],
    vectorizer: GoldTensorVectorizationTool,
    data_key: str,
    vectorized_key: str,
    target_key: str | None = None,
    label_key: str | None = None,
    target_to_label: dict[tuple[int, ...], str] | None = None,
    merge_multilabels: bool = False,
    exclude_labels: set[str] | None = None,
    to_keep: list[str] | None = None,
    starts: int = 0,
    exclude_full_zero_target: bool = True,
) -> dict[str, Any]:
    """Vectorize a batch and insert the results into a PixelTable table.

    This function vectorizes the data in the provided batch using the specified
    GoldTensorVectorizationTool and inserts the resulting vectors into the given PixelTable table.

    Args:
        batch: The batch dictionary containing data to vectorize.
        vectorizer: The GoldTensorVectorizationTool instance to use for vectorization.
        data_key: Key in the batch dictionary that contains the data to vectorize.
        vectorized_key: Column name to store the resulting vectors in the PixelTable table.
        target_key: Optional key in the batch dictionary containing the target used to filter vectors.
        label_key: Optional key in the batch dictionary containing the labels.
        target_to_label: Optional mapping from target values to labels for binarization.
        merge_multilabels: Whether to merge multiple labels into a single label. Default is False.
        exclude_labels: Optional set of label strings to exclude from vectorization. Default is None.
        to_keep: Optional list of additional keys to preserve from the batch.
        starts: Starting index for assigning new `idx_vector` values.
        exclude_full_zero_target: Whether to exclude samples with a full zero target when binarizing
        targets based on the target_to_label mapping. Default is True.
    """
    # when the target_key is not provided or not present in the batch
    # the target is None but the label might need to be unwrapped
    if target_key is None or target_key not in batch:
        target = None
        if label_key is not None and label_key in batch:
            batch = transform_batch_from_multilabel_to_independent_labels(
                batch=batch,
                label_key=label_key,
                merge_labels=merge_multilabels,
                exclude_labels=exclude_labels,
            )

    else:
        # in presence of multiple labels and a target, the batch is "augmented"
        # to have one entry per label by binarizing the target based on the target-label mapping.
        if target_to_label is not None:
            batch = transform_batch_from_multiple_to_binarized_targets(
                batch=batch,
                target_key=target_key,
                label_key=label_key,
                target_to_label=target_to_label,
                merge_labels=merge_multilabels,
                exclude_full_zero=exclude_full_zero_target,
                exclude_labels=exclude_labels,
            )

        target = batch[target_key]

    if not batch:
        return {}

    vectorized = vectorizer.vectorize(
        batch[data_key],
        target,
    )

    batch = unwrap_vectors_in_batch(
        vectorized=vectorized,
        vectorized_key=vectorized_key,
        batch=batch,
        starts=starts,
        to_keep=to_keep,
        label_key=label_key,
        exclude_labels=exclude_labels,
    )

    return batch
