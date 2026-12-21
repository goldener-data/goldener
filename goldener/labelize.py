"""Predict labels from one-hot reference targets and persist class confidences.

- `GoldLabelPredictionTool` defines the tensor-facing fitted prediction interface.
- `GoldKnnLabelPredictionTool` computes class probabilities from neighbor votes.
- `GoldLabelPredictor` orchestrates resumable, vector-indexed
  prediction for datasets and local PixelTable tables.

Use after `goldener.vectorize.GoldVectorizer`, optionally on reference samples
chosen with `goldener.select.GoldSelector`.
"""

from abc import abstractmethod
from collections import defaultdict
from logging import getLogger
from typing import Any, Callable, Literal

import pixeltable as pxt
import torch
from pixeltable import Error
from pixeltable.catalog import Table
from pixeltable.type_system import ArrayType
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from goldener.do import GoldDoerWithTable
from goldener.profile import GoldTool
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    check_pxt_table_has_primary_key,
    get_expr_from_column_name,
    get_valid_table,
    make_batch_ready_for_table,
    get_sample_row_from_idx,
    validate_vector_column,
)
from goldener.select import DistanceType
from goldener.torch_utils import get_dataset_sample_dict
from goldener.utils import (
    filter_batch_from_indices,
    validate_scalar,
    validate_batched_tensor,
)

logger = getLogger(__name__)


class GoldLabelPredictionTool(GoldTool):
    """Fit vectors with one-hot targets and return a confidence for each class.

    Attributes:
        device: Device used for computation, default CPU.
        fitted: Whether the tool is ready to predict.
    """

    def __init__(self, device: torch.device | str = "cpu") -> None:
        """Initialize the computation device.

        Args:
            device: Torch device used for computation.
        """
        self.device = torch.device(device)

    @property
    @abstractmethod
    def fitted(self) -> bool:
        """Whether reference vectors and targets have been fitted."""

    @abstractmethod
    def fit(self, x: torch.Tensor, target: torch.Tensor) -> None:
        """Fit reference vectors and their single-label, one-hot targets.

        Args:
            x: Nonempty floating matrix `(num_vectors, feature_dim)`.
            target: Binary tensor `(num_vectors, num_classes)` with one row per
                reference vector and one column per class. Each row has exactly one
                1 and zeros elsewhere. Column order determines prediction order.

        Raises:
            ValueError: If vectors or targets violate this contract.
        """

    @abstractmethod
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return probabilities for every query vector and fitted class.

        Args:
            x: Floating matrix `(num_vectors, feature_dim)`.

        Returns:
            Floating `(num_vectors, num_classes)` tensor in fitted target column
            order, on the query device and with its dtype. Rows sum to one.

        Raises:
            ValueError: If unfitted or the input is invalid.
        """


class GoldKnnLabelPredictionTool(GoldLabelPredictionTool):
    """Predict class probabilities as the fraction of nearest neighbors per class.

    Each neighbor votes for the class marked by its one-hot target. Classes
    with no reference votes have zero probability. Equal distances use reference
    order to break ties. No randomness is used. Vectors and targets are copied
    at fit time and kept in memory. Query blocks limit temporary distance and
    voting storage. When fewer than `k` references exist, all are used.

    Attributes:
        k: Positive number of neighbors, default 5.
        distance: Distance metric, default cosine.
        distance_batch_size: Maximum query rows per distance block, default 1024.
        reference_bank: Fitted vectors on `device`, or None before fitting.
        targets: Boolean one-hot reference targets on `device`, or None before fitting.
        num_classes: Number of target columns, including classes with no references.
    """

    def __init__(
        self,
        k: int = 5,
        distance: DistanceType = DistanceType.COSINE,
        device: torch.device | str = "cpu",
        distance_batch_size: int = 1024,
    ) -> None:
        """Configure exact nearest-neighbor voting.

        Args:
            k: Positive neighbor count, capped at the fitted reference count.
            distance: Pairwise distance metric.
            device: Computation device.
            distance_batch_size: Positive query block size.

        Raises:
            ValueError: If a size is not a positive integer.
        """
        super().__init__(device)

        validate_scalar(
            k, "k", kind="integer", require_nonnegative=True, allow_zero=False
        )
        validate_scalar(
            distance_batch_size,
            "distance_batch_size",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )

        self.k = k
        self.distance = distance
        self.distance_batch_size = distance_batch_size
        self.reference_bank: torch.Tensor | None = None
        self.targets: torch.Tensor | None = None
        self.num_classes = 0

    @property
    def fitted(self) -> bool:
        """Whether vectors and targets have been fitted."""
        if self.reference_bank is not None and self.targets is None:
            raise ValueError("Reference vectors exist but targets are missing.")

        return self.reference_bank is not None

    def fit(self, x: torch.Tensor, target: torch.Tensor) -> None:
        """Copy reference vectors and their multi-hot targets.

        Args:
            x: Nonempty finite floating matrix `(num_vectors, feature_dim)`.
            target: Multi-hot tensor `(num_vectors, num_classes)`. All non-zero values are treated as 1.
            Each row must have at least one class.

        Raises:
            ValueError: If references or targets are invalid.
        """
        validate_batched_tensor(
            x,
            dim=2,
            batch_size=None,
            name="reference vectors",
            kind="floating",
        )
        multi_hot_target = (target > 0).int().to(self.device)
        if not torch.all(multi_hot_target.sum(dim=1) > 0):
            raise ValueError(
                "Reference targets must be multi-hot encoded with at least 1 class per row."
            )
        validate_batched_tensor(
            multi_hot_target,
            dim=2,
            batch_size=len(x),
            name="reference targets",
            kind="integer",
        )

        if self.k > len(x):
            raise ValueError(
                f"Number of neighbors k={self.k} exceeds the number of reference vectors {len(x)}."
            )

        self.reference_bank = x.detach().clone().to(self.device)
        self.targets = multi_hot_target
        self.num_classes = multi_hot_target.shape[1]

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Compute class vote fractions for query vectors.

        Args:
            x: Floating matrix `(num_vectors, feature_dim)`.

        Returns:
            Probabilities `(num_vectors, num_classes)` in fitted target column order,
            on the query device and with its dtype.

        Raises:
            ValueError: If unfitted, feature widths differ, or distances are nonfinite.
        """
        if not self.fitted:
            raise ValueError("Fit reference vectors and targets before predicting.")

        validate_batched_tensor(
            x,
            dim=2,
            batch_size=None,
            name="query vectors",
            kind="floating",
        )

        reference = self.reference_bank
        assert reference is not None and self.targets is not None
        if x.shape[1] != reference.shape[1]:
            raise ValueError(
                "Query feature_dim must match the fitted reference feature_dim."
            )

        result = torch.zeros(
            (len(x), self.num_classes), device=self.device, dtype=x.dtype
        )
        k = self.k
        for start in range(0, len(x), self.distance_batch_size):
            x_batch = x[start : start + self.distance_batch_size]
            distances = self.distance.distance_function(x_batch, reference)

            validate_batched_tensor(
                distances,
                dim=2,
                batch_size=len(x_batch),
                name="query distances",
                kind="floating",
            )

            neighbors = distances.argsort(dim=1, stable=True)[:, :k]
            votes = self.targets[neighbors].sum(dim=1)
            result[start : start + len(votes)] = votes

        return (result / k).to(device=x.device, dtype=x.dtype)


class GoldLabelPredictor(GoldDoerWithTable):
    """Persist label predictions for vectorized samples.

    The GoldLabelPredictor processes a dataset or PixelTable table to predict
    class confidences for already vectorized representations using a fitted label
    prediction tool. Results are stored in a local PixelTable table (specified
    by `table_path`) so that repeated calls reuse completed predictions.

    Prediction runs sequentially in batches of up to `batch_size` vectors.
    The table schema is created or validated automatically and includes `idx`
    and `idx_vector` to link predictions to samples and vectors. Each prediction
    is stored as a one-dimensional array in the tool's target column order.

    Attributes:
        table_path: Path to the local PixelTable table for prediction results.
        predictor: Label prediction tool. Fit it before predicting query vectors.
        vectorized_key: Key containing vectorized data. Defaults to "vectorized".
        prediction_key: Column name for class confidences. Defaults to "prediction".
        chunk: Optional chunk setting. Use to distribute prediction across multiple machines. Defaults to None for single-machine processing.
        include_vectorized_in_table: Whether to retain query vectors from Table
            inputs. Defaults to False. Dataset inputs always retain vectors.
            Retained bfloat16 tensors are converted to float32 for storage.
        distribute: Whether to use distributed processing. Must be False.
        collate_fn: Collate function for the DataLoader. Defaults to
            `collate_keeping_sequences_as_sequences`.
        to_keep_schema: Optional dictionary mapping additional source columns to
            their PixelTable types.
        min_pxt_insert_size: Minimum number of source rows to buffer before
            inserting them into PixelTable. Defaults to 100.
        batch_size: Batch size for ingestion and prediction. Defaults to 1.
        num_workers: Number of DataLoader workers. Defaults to 0.
        allow_existing: Whether to reuse an existing table. Defaults to True.
        drop_table: Whether to drop the table after creating the dataset in
            `predict_in_dataset`. Defaults to False.
        max_batches: Optional limit on input batches examined while staging rows
            per call. Defaults to None for the complete input. Prediction processes
            all staged rows with null predictions.
    """

    _MINIMAL_SCHEMA: dict[str, type] = {
        "idx": pxt.Required[pxt.Int],
        "idx_vector": pxt.Required[pxt.Int],
    }

    def __init__(
        self,
        table_path: str,
        predictor: GoldLabelPredictionTool,
        vectorized_key: str = "vectorized",
        prediction_key: str = "prediction",
        include_vectorized_in_table: bool = False,
        to_keep_schema: dict[str, type] | None = None,
        min_pxt_insert_size: int = 100,
        chunk: int | None = None,
        collate_fn: Callable | None = None,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        drop_table: bool = False,
        max_batches: int | None = None,
    ) -> None:
        """Initialize the GoldLabelPredictor.

        Args:
            table_path: Path to store the PixelTable table.
            predictor: Label prediction tool to fit before predicting.
            vectorized_key: Input vector column or dataset item key.
            prediction_key: Output column for per-vector class confidences.
            include_vectorized_in_table: Retain original vectors for Table input.
                Dataset-backed prediction tables always retain vectors.
            to_keep_schema: Optional schema for additional columns to preserve.
            min_pxt_insert_size: Minimum number of source rows to accumulate
                before inserting into PixelTable. Defaults to 100.
            chunk: Optional chunk setting. Prediction currently uses `batch_size`.
            collate_fn: Optional DataLoader collator. Defaults to
                `collate_keeping_sequences_as_sequences`.
            batch_size: Batch size for ingestion and prediction. Defaults to 1.
            num_workers: Number of DataLoader workers. Defaults to 0.
            allow_existing: Whether to allow using an existing table. Defaults to True.
            distribute: Whether to use distributed prediction. Must be False.
            drop_table: Whether to drop the table after dataset creation when
                using `predict_in_dataset`. Defaults to False.
            max_batches: Optional input batch limit while staging rows per call.
                Defaults to None for the complete input.

        Raises:
            ValueError: If column names collide or redefine identity columns.
            NotImplementedError: If distributed processing is requested.
        """
        self.predictor = predictor
        self.vectorized_key = vectorized_key
        self.prediction_key = prediction_key
        self.include_vectorized_in_table = include_vectorized_in_table
        self.chunk = chunk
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
        )

    @property
    def distribute(self) -> bool:
        """Whether distributed processing is enabled."""
        return False

    @distribute.setter
    def distribute(self, value: bool) -> None:
        """Set whether distributed processing is enabled.

        Raises:
            NotImplementedError: If `value` is True.
        """
        if value:
            raise NotImplementedError(
                "Distributed processing is not implemented for GoldLabelPredictor."
            )

    def predict_in_dataset(
        self,
        to_label: Dataset | Table,
    ) -> GoldPxtTorchDataset:
        """Predict labels for vectorized samples and return a GoldPxtTorchDataset.

        This method calls `predict_in_table` to populate or resume the prediction
        table, then wraps its per-vector results in a `GoldPxtTorchDataset`. If
        `drop_table` is True, the table is removed after the cached dataset is
        created. To aggregate results by sample when the table is retained, use
        `get_label_predictions(..., idx_key="idx")`.

        Args:
            to_label: Dataset or Table containing query vectors, as accepted by
                `predict_in_table`.

        Returns:
            A `GoldPxtTorchDataset` with class confidences under `prediction_key`,
            sample IDs under `idx`, vector IDs under `idx_vector`, and configured
            retained columns.

        Raises:
            ValueError: If the predictor is unfitted or input validation in
                `predict_in_table` fails.
        """
        table = self.predict_in_table(to_label)
        dataset = GoldPxtTorchDataset(table, keep_cache=True)

        if self.drop_table:
            pxt.drop_table(table)

        return dataset

    def predict_in_table(
        self,
        to_label: Dataset | Table,
    ) -> Table:
        """Predict labels for vectorized samples and store results in a PixelTable table.

        The fitted tool processes query vectors and stores class confidences
        in the table specified by `table_path`. Repeated calls reuse completed
        predictions by vector ID. Keep inputs, tool state, and prediction settings
        consistent when resuming.

        `max_batches` limits the input batches examined while staging rows per call.
        Prediction processes all staged rows with null predictions. Increase or
        remove the limit to stage later input batches on subsequent calls.

        Args:
            to_label: Dataset or Table to predict. Dataset items provide a 1D
                floating vector under `vectorized_key`; collation produces a 2D
                tensor of vectors shaped `(batch_size, feature_dim)`. Missing
                dataset `idx_vector` values default to row positions, and missing
                `idx` values default to vector IDs. Table inputs require
                `vectorized_key`, `idx`, and unique `idx_vector` values.

        Returns:
            A PixelTable Table with one class-confidence array per completed vector
            under `prediction_key`, sample IDs under `idx`, vector IDs under
            `idx_vector`, and configured retained columns.

        Raises:
            ValueError: If the predictor is unfitted or inputs or the destination
                schema are invalid.
        """
        if not self.predictor.fitted:
            raise ValueError("Fit the predictor with a reference before predicting.")

        prediction_table = self.setup_prediction_table(to_label)

        source_table = to_label if isinstance(to_label, Table) else prediction_table

        if self.distribute:
            self._distributed_predict(
                prediction_table=prediction_table, to_label=source_table
            )
        else:
            self._sequential_predict(
                prediction_table=prediction_table, to_label=source_table
            )

        return prediction_table

    def setup_prediction_table(self, to_label: Dataset | Table) -> Table:
        """Set up the prediction table based on the source dataset or table.

        Args:
            to_label: Dataset or Table containing already vectorized samples.
                Missing dataset vector IDs are generated from row positions.

        Returns:
            A PixelTable Table populated with source rows and retained columns.
            Existing and supplied predictions are preserved. Other new rows have
            null predictions. This method stages rows without running the predictor.

        Raises:
            ValueError: If `allow_existing` is False and the table already exists,
                or required columns, vectors, indices, or stored schema are invalid.
        """
        logger.info(f"Loading the existing prediction table from {self.table_path}")
        try:
            old_prediction_table = pxt.get_table(
                self.table_path, if_not_exists="ignore"
            )
        except Error:
            logger.info(f"No existing prediction table from {self.table_path}")
            old_prediction_table = None

        if old_prediction_table is not None:
            if not self.allow_existing:
                raise ValueError(
                    f"Table at path {self.table_path} already exists and allow_existing is set to False."
                )
            check_pxt_table_has_primary_key(old_prediction_table, {"idx_vector"})

        if isinstance(to_label, Table):
            prediction_table = self._prediction_table_from_table(
                to_label, old_prediction_table
            )
        else:
            prediction_table = self._prediction_table_from_dataset(
                to_label, old_prediction_table
            )
        return prediction_table

    def _prediction_table_from_table(
        self, predict_from: Table, old_prediction_table: Table | None
    ) -> Table:
        """Create or validate the prediction table schema from a PixelTable table.

        Args:
            predict_from: The source PixelTable table with query vectors.
            old_prediction_table: Existing result table when resuming, or None.

        Returns:
            The prediction table populated with source rows and predictions.

        Raises:
            ValueError: If a required column is missing, a retained vector column has an
                incompatible shape, or source rows fail validation.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()
        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        prediction_table = get_valid_table(
            table=old_prediction_table
            if old_prediction_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )

        if self.vectorized_key not in predict_from.columns():
            raise ValueError(
                f"Source table does not contain "
                f"the required column {self.vectorized_key}."
            )

        prediction_table_cols = prediction_table.columns()
        if self.prediction_key not in prediction_table_cols:
            prediction_table.add_column(
                if_exists="error", **{self.prediction_key: pxt.Array}
            )

        if (
            self.include_vectorized_in_table
            and self.vectorized_key not in prediction_table_cols
        ):
            idx_vectors = [
                row["idx_vector"] for row in predict_from.sample(1).collect()
            ]
            if not idx_vectors:
                raise ValueError(
                    f"Source table at {self.table_path} is empty, cannot sample vectorized data for schema inference."
                )
            sample = get_sample_row_from_idx(
                predict_from,
                idx_key="idx_vector",
                # make sure to take an existing vector
                idx=idx_vectors[0],
                collate_fn=self.collate_fn,
                expected_keys=[self.vectorized_key],
            )

            vectorized_value = sample[self.vectorized_key].squeeze(0)
            prediction_table.add_column(
                **{
                    self.vectorized_key: pxt.Array[  # type: ignore[misc]
                        vectorized_value.shape, pxt.Float
                    ]
                }
            )

        if self.include_vectorized_in_table:
            validate_vector_column(prediction_table, self.vectorized_key)

        if prediction_table.count() > 0:
            to_predict_indices = set(
                [
                    row["idx_vector"]
                    for row in predict_from.select(predict_from.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            already_in_scoring = set(
                [
                    row["idx_vector"]
                    for row in prediction_table.select(prediction_table.idx_vector)
                    .distinct()
                    .collect()
                ]
            )
            still_to_add = to_predict_indices.difference(already_in_scoring)
            if not still_to_add:
                logger.info(
                    f"The scoring table is already initialized in {self.table_path}"
                )
                return prediction_table

        col_list = ["idx", self.vectorized_key]
        predict_from_cols = predict_from.columns()
        if self.to_keep_schema is not None:
            col_list.extend(list(self.to_keep_schema.keys()))
        if self.prediction_key in predict_from_cols:
            col_list.append(self.prediction_key)

        self._add_rows_to_prediction_table_from_dataset(
            predict_from=GoldPxtTorchDataset(
                predict_from.select(
                    *[
                        get_expr_from_column_name(predict_from, col)
                        for col in dict.fromkeys(col_list + ["idx_vector"])
                    ]
                ),
                keep_cache=False,
            ),
            prediction_table=prediction_table,
            include_vectorized=self.include_vectorized_in_table,
        )
        return prediction_table

    def _prediction_table_from_dataset(
        self, predict_from: Dataset, old_prediction_table: Table | None
    ) -> Table:
        """Create or validate the prediction table schema from a PyTorch Dataset.

        Args:
            predict_from: The source dataset with query vectors.
            old_prediction_table: Existing result table when resuming, or None.

        Returns:
            The prediction table populated with source rows and predictions.
            Dataset inputs always retain their vectors in the result table.

        Raises:
            ValueError: If the result table has an incompatible schema or the input
                vectors fail validation.
        """
        minimal_schema = self._MINIMAL_SCHEMA.copy()
        if self.to_keep_schema is not None:
            minimal_schema |= self.to_keep_schema

        prediction_table = get_valid_table(
            table=old_prediction_table
            if old_prediction_table is not None
            else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="idx_vector",
        )

        prediction_table_cols = prediction_table.columns()
        if self.vectorized_key not in prediction_table_cols:
            sample = get_dataset_sample_dict(
                predict_from,
                collate_fn=self.collate_fn,
                expected=[self.vectorized_key],
            )

            vectors = sample[self.vectorized_key]
            validate_batched_tensor(
                vectors,
                2,
                None,
                self.__class__.__name__,
                kind="floating",
            )
            vectorized_value = vectors[0]
            prediction_table.add_column(
                **{
                    self.vectorized_key: pxt.Array[  # type: ignore[misc]
                        tuple(vectorized_value.shape), pxt.Float
                    ]
                }
            )
        validate_vector_column(prediction_table, self.vectorized_key)

        if self.prediction_key not in prediction_table.columns():
            prediction_table.add_column(
                if_exists="error", **{self.prediction_key: pxt.Array}
            )

        self._add_rows_to_prediction_table_from_dataset(
            predict_from, prediction_table, include_vectorized=True
        )
        return prediction_table

    def _add_rows_to_prediction_table_from_dataset(
        self,
        predict_from: Dataset,
        prediction_table: Table,
        include_vectorized: bool = False,
    ) -> None:
        """Populate the prediction table in batches, preserving existing rows.

        Missing vector IDs default to row positions and missing sample IDs default
        to vector IDs. `max_batches` limits input batches examined before prediction.

        Args:
            predict_from: The source dataset with query vectors.
            prediction_table: The result table to populate.
            include_vectorized: Whether to copy the vectors into the result table.

        Raises:
            ValueError: If input vectors or indices fail validation.
        """
        dataloader = DataLoader(
            predict_from,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )

        # the vectors already present in the prediction table will be excluded
        # from the batches to process to avoid duplicates and speed up processing
        to_exclude_from_batch = {
            int(row["idx_vector"])
            for row in prediction_table.select(prediction_table.idx_vector).collect()
        }

        ready_to_insert: list[dict[str, Any]] = []

        for batch_idx, batch in tqdm(
            enumerate(dataloader),
            desc="Initializing rows for the prediction table",
            total=len(dataloader) if hasattr(predict_from, "__len__") else None,
        ):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break

            validate_batched_tensor(
                batch[self.vectorized_key],
                dim=2,
                batch_size=None,
                name="vectorized input",
                kind="floating",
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

            # Remove the vectors already present in the scoring table to avoid duplicates and speed up processing
            if to_exclude_from_batch:
                batch = filter_batch_from_indices(
                    batch,
                    to_exclude_from_batch,
                    index_key="idx_vector",
                )

                if len(batch) == 0:
                    continue  # all samples already described

            if self.prediction_key not in batch:
                batch[self.prediction_key] = [
                    None for _ in range(len(batch[self.vectorized_key]))
                ]

            # add newly added vectors to the exclusion set to avoid duplicates in the next batches
            to_exclude_from_batch.update(
                [
                    int(idx.item() if isinstance(idx, torch.Tensor) else idx)
                    for idx in batch["idx_vector"]
                ]
            )

            to_insert_keys = ["idx", self.prediction_key]
            if self.to_keep_schema is not None:
                to_insert_keys.extend(list(self.to_keep_schema.keys()))
            if include_vectorized:
                to_insert_keys.append(self.vectorized_key)
            for key in to_insert_keys:
                value = batch[key]
                if isinstance(value, torch.Tensor) and isinstance(
                    prediction_table.select().schema[key], ArrayType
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
                prediction_table.insert(ready_to_insert)
                ready_to_insert = []

        if ready_to_insert:
            prediction_table.insert(ready_to_insert)

    def _distributed_predict(self, prediction_table: Table, to_label: Table) -> None:
        """Reject distributed label prediction.

        Args:
            prediction_table: The table in which to store predictions.
            to_label: The source table containing query vectors.

        Raises:
            NotImplementedError: Distributed label prediction is unavailable.
        """
        raise NotImplementedError("Distributed label prediction is not implemented.")

    def _sequential_predict(self, prediction_table: Table, to_label: Table) -> None:
        """Predict class confidences for vectors with null predictions.

        Each completed batch is converted to NumPy arrays and written to
        PixelTable by vector ID.

        Args:
            prediction_table: The table in which to store predictions.
            to_label: The source table containing query vectors.
        """
        prediction_col = get_expr_from_column_name(
            prediction_table, self.prediction_key
        )

        pending_vector_indices = [
            int(row["idx_vector"])
            for row in prediction_table.where(prediction_col == None)  # noqa: E711
            .select(prediction_table.idx_vector)
            .collect()
        ]

        vector_table = (
            prediction_table if self.include_vectorized_in_table else to_label
        )
        vector_col = get_expr_from_column_name(vector_table, self.vectorized_key)

        for batch_idx, start in enumerate(
            range(0, len(pending_vector_indices), self.batch_size)
        ):
            vector_indices = pending_vector_indices[start : start + self.batch_size]

            indices_and_vectors = {
                int(row["idx_vector"]): torch.as_tensor(row[self.vectorized_key])
                for row in vector_table.where(
                    vector_table.idx_vector.isin(vector_indices)
                )
                .select(vector_table.idx_vector, vector_col)
                .collect()
            }
            vector_indices = list(indices_and_vectors.keys())
            vectors = torch.stack(list(indices_and_vectors.values()))
            predictions = self.predictor.predict(vectors)

            prediction_table.batch_update(
                {
                    "idx_vector": int(idx_vector),
                    self.prediction_key: prediction.detach().cpu().numpy(),
                }
                for idx_vector, prediction in zip(vector_indices, predictions)
            )
            logger.info(
                f"Predicted labels for {len(indices_and_vectors)} vectors from batch {batch_idx}"
            )

    @staticmethod
    def get_label_predictions(
        table: Table,
        prediction_key: str = "prediction",
        idx_key: Literal["idx", "idx_vector"] = "idx_vector",
        target_position: int | None = None,
        threshold: float | None = None,
        k: int | None = None,
        best: bool = True,
        aggregation: Callable[[torch.Tensor], torch.Tensor] = torch.max,
    ) -> dict[int, torch.Tensor]:
        """Retrieve completed class confidences by vector or sample ID.

        Args:
            table: PixelTable table with one prediction array per vector.
            prediction_key: Prediction column name.
            idx_key: Use "idx_vector" for stored predictions or "idx" to
                aggregate completed predictions from vectors of the same sample.
            target_position: Zero-based position in the prediction array, or None
                to return all positions.
            threshold: Keep an ID if any returned confidence is strictly above
                this value when best=True, or strictly below it when best=False.
            k: Maximum number of IDs to return, or None for all matches.
            best: Rank by highest confidence when True or lowest when False.
                With a target position, rank by that confidence alone.
            aggregation: Function reducing the 1D tensor of vector confidences
                for each sample and class to a scalar. Defaults to torch.max.
                Used only with idx_key="idx".

        Returns:
            A dictionary mapping the IDs to 1D tensors of class confidences, or scalar
            tensors when a target position is selected. Pending rows are omitted.
            When k is provided, entries are returned in rank order.

        Raises:
            ValueError: If idx_key, k, or target_position is invalid.
        """
        validate_scalar(
            k, "k", kind="integer", allow_none=True, require_nonnegative=True
        )
        validate_scalar(
            target_position,
            "target_position",
            kind="integer",
            allow_none=True,
            require_nonnegative=True,
        )
        if idx_key not in ("idx", "idx_vector"):
            raise ValueError("idx_key must be either 'idx' or 'idx_vector'.")

        idx_col = get_expr_from_column_name(table, idx_key)
        prediction_col = get_expr_from_column_name(table, prediction_key)
        rows = (
            table.where(prediction_col != None)  # noqa: E711
            .select(idx_col, prediction_col)
            .collect()
        )

        predictions: dict[int, torch.Tensor] = {}
        scores_per_index: dict[int, list[torch.Tensor]] = defaultdict(list)
        for row in rows:
            idx = int(row[idx_key])
            prediction = torch.as_tensor(row[prediction_key])
            if target_position is not None:
                if target_position >= len(prediction):
                    raise ValueError("target_position is outside the prediction array.")
                prediction = prediction[target_position]
            if idx_key == "idx_vector":
                predictions[idx] = prediction
            else:
                scores_per_index[idx].append(prediction)

        for idx, values in scores_per_index.items():
            stacked = torch.stack(values)
            if target_position is None:
                predictions[idx] = torch.stack(
                    [aggregation(scores) for scores in stacked.unbind(dim=1)]
                )
            else:
                predictions[idx] = aggregation(stacked)

        if threshold is not None:
            predictions = {
                idx: prediction
                for idx, prediction in predictions.items()
                if (prediction > threshold if best else prediction < threshold).any()
            }

        if k is not None:
            extreme = torch.max if best else torch.min
            predictions = dict(
                sorted(
                    predictions.items(),
                    key=lambda item: extreme(item[1]).item(),
                    reverse=best,
                )[:k]
            )

        return predictions
