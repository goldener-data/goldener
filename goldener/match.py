"""Compare distributions of vectors produced by goldener.vectorize.GoldVectorizer.

- `GoldDatasetMatchingTool` fits a reference population and compares a query tensor.
- `GoldMMDMatchingTool` tests for distribution shift by permuting group membership.
- `GoldDatasetMatcher` reads datasets or tables and stores one report per comparison.
"""

from abc import ABC, abstractmethod
from collections.abc import Sized
from hashlib import sha256
from logging import getLogger
from random import Random
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import pixeltable as pxt
import torch
from pixeltable.catalog import Table
from pixeltable.type_system import IntType, JsonType, StringType
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset
from tqdm import tqdm

from goldener.distance import DistanceType
from goldener.do import GoldDoerWithTable
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    check_pxt_table_has_primary_key,
    create_pxt_dirs_for_path,
    get_pxt_table_primary_keys,
    get_valid_table,
    make_batch_ready_for_table,
    validate_vector_column,
)
from goldener.reduce import GoldReductionToolWithFit
from goldener.utils import validate_batched_tensor, validate_scalar

logger = getLogger(__name__)


class GoldDatasetMatchingTool(ABC):
    """Compare a query population to a fitted reference in a shared feature space.

    Attributes:
        distance: Metric for comparing vectors, defaulting to cosine distance.
        device: Computation device, defaulting to CPU.
    """

    def __init__(
        self,
        distance: DistanceType = DistanceType.COSINE,
        device: torch.device | str = "cpu",
    ) -> None:
        """Configure pairwise comparisons.

        Args:
            distance: Metric used by the test.
            device: Device on which to compute the test.
        """
        self.distance = distance
        self.device = torch.device(device)

    @property
    @abstractmethod
    def fitted(self) -> bool:
        """Whether the tool has a fitted reference."""

    @abstractmethod
    def fit(self, x: torch.Tensor) -> None:
        """Replace the reference population.

        Args:
            x: Floating reference vectors shaped `(num_vectors, feature_dim)`.
        """

    @abstractmethod
    def match(self, x: torch.Tensor) -> dict[str, float]:
        """Compare a query population to the fitted reference.

        Args:
            x: Floating query vectors shaped `(num_vectors, feature_dim)`.

        Returns:
            Named statistics for the entire comparison.
        """


class GoldMMDMatchingTool(GoldDatasetMatchingTool):
    """Test for distribution shift using squared maximum mean discrepancy (MMD).

    The biased estimate includes self-pairs and supports singleton groups. The
    kernel is exp(-distance) for cosine and exp(-distance² / 2) for Euclidean
    distance.

    The pooled kernel requires quadratic memory in the combined number of rows.

    Attributes:
        distance: Cosine (default) or Euclidean.
        device: Device for reference storage and kernel calculations (default CPU).
        n_permutations: Number of random relabelings, default 99.
        fitted: Whether an independent reference copy is stored in memory.
        random_state: Snapshot of the permutation generator.
    """

    def __init__(
        self,
        distance: DistanceType = DistanceType.COSINE,
        device: torch.device | str = "cpu",
        n_permutations: int = 99,
        generator: torch.Generator | None = None,
    ) -> None:
        """Configure the permutation test.

        Args:
            distance: Metric for the kernel.
            device: Computation device.
            n_permutations: Positive permutation count.
            random_state: Optional generator.
            generator: Optional caller-owned generator advanced by detection.

        Raises:
            ValueError: For invalid configuration or simultaneous seed and generator.
        """
        super().__init__(distance, device)
        validate_scalar(
            n_permutations,
            "n_permutations",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )

        self.n_permutations = n_permutations
        self._generator = generator if generator is not None else torch.Generator()

        self._reference: torch.Tensor | None = None

    @property
    def random_state(self) -> torch.Tensor:
        """Return an independent snapshot without drawing a permutation."""
        return self._generator.get_state().clone()

    def update_random_state(self, state: torch.Tensor) -> None:
        """Restore the permutation generator.

        Args:
            state: A previous `random_state` snapshot.
        """
        self._generator.set_state(state)

    @property
    def fitted(self) -> bool:
        """Whether reference vectors are available."""
        return self._reference is not None

    def fit(self, x: torch.Tensor) -> None:
        """Store an independent reference copy.

        Args:
            x: Nonempty finite floating matrix with one vector per row.

        Raises:
            ValueError: If the reference matrix is invalid.
        """
        validate_batched_tensor(x, 2, None, "x", kind="floating")
        self._reference = x.detach().to(self.device).clone()

    def match(self, x: torch.Tensor) -> dict[str, float]:
        """Test equality of distributions by shuffling the pooled group labels.

        Args:
            x: Nonempty finite floating matrix with the fitted feature width.

        Returns:
            `mmd2` and a one-sided `p_value` counting ties and including the
            observed assignment. Exchangeability under the null is required.

        Raises:
            ValueError: If unfitted or given an invalid query matrix.
        """
        if not self.fitted:
            raise ValueError("Call fit before detect.")
        validate_batched_tensor(x, 2, None, "x", kind="floating")
        query = x.detach().to(self.device)

        assert self._reference is not None  # for mypy
        if query.shape[1] != self._reference.shape[1]:
            raise ValueError("Query and reference must have the same feature width.")

        pooled = torch.cat((self._reference, query))
        kernel = self.distance.distance_function(pooled, pooled)
        if self.distance == DistanceType.EUCLIDEAN:
            kernel.square_().mul_(0.5)
        kernel.neg_().exp_()
        n = len(self._reference)
        weights = pooled.new_full(
            (self.n_permutations + 1, len(pooled)), -1 / len(query)
        )
        weights[0, :n] = 1 / n
        for row in weights[1:]:
            indices = torch.randperm(
                len(pooled), generator=self._generator, device=self._generator.device
            )
            row[indices[:n].to(self.device)] = 1 / n
        statistics = ((weights @ kernel) * weights).sum(dim=1).clamp_min_(0)
        observed = statistics[0]
        tolerance = 64 * torch.finfo(kernel.dtype).eps
        count = (statistics[1:] >= observed - tolerance).sum().item()
        return {
            "mmd2": observed.item(),
            "p_value": (1 + count) / (1 + self.n_permutations),
        }


class GoldDatasetMatcher(GoldDoerWithTable):
    """Compare two populations of vectorized samples and store a report for each comparison.

    The GoldDatasetMatcher processes a PyTorch Dataset or a PixelTable Table using a
    `GoldDatasetMatchingTool`. Fit the tool on a reference population with
    `fit_detector` to compare several populations against it, or pass a reference
    directly to `match_in_table` or `match_in_dataset`. An optional reducer is fitted
    on the reference vectors and applied to both populations. The fitted state is
    kept in memory and must be restored by fitting again in a new process.

    Each comparison produces one row in the local PixelTable table at `table_path`.
    The primary key `name` identifies the report, `size` records the full number of
    vectors checked, and `match_key` holds the statistics returned by the tool.
    Completed reports remain available through `get_match`. Reusing a completed
    name raises an error before any vectors are processed.

    Input tables are read directly. Dataset inputs are loaded in batches and saved
    in intermediate PixelTable tables as float32 NumPy arrays. Each vector has a
    unique `idx_vector` and an `idx` identifying its source sample. Several vectors
    may share the same `idx`. If loading is interrupted, repeat the call with the
    same ordered inputs and report name to resume from the stored rows.

    Matching runs sequentially. Distributed processing is not implemented.

    Attributes:
        table_path: Path to the local PixelTable table containing the report history.
        matcher: GoldDatasetMatchingTool used to compare the vector populations.
            Defaults to a new GoldMMDMatchingTool.
        reducer: Optional GoldReductionToolWithFit for dimensionality reduction
            before matching. It must support transformation of new vectors.
        match_key: JSON column containing the statistics for each comparison.
            Defaults to "match".
        vectorized_key: Key containing one floating vector per input row.
            Defaults to "vectorized".
        chunk: Optional positive limit on the number of vectors used from each
            population. Larger populations are sampled once, uniformly without
            replacement. Defaults to None, which uses all vectors.
        batch_size: Number of dataset rows per DataLoader batch. Defaults to 1.
        num_workers: Number of workers for the PyTorch DataLoader. Defaults to 0.
        allow_existing: Whether to allow appending to an existing report table
            and resuming interrupted dataset loading. Defaults to True.
        distribute: Whether to use distributed processing. Only False is supported.
        max_batches: Optional positive limit on new batches loaded per dataset
            in each call. Defaults to None, which loads the complete dataset.
        random_state: Optional seed for sampling and the default matching tool.
        drop_table: Whether to drop intermediate vector tables created by a
            successful comparison. Defaults to False. The report history, input
            tables and the table returned by `fit_detector` are retained.
        collate_fn: Function that collates dataset items into dictionaries with
            a tensor of shape `(batch_size, feature_dim)` under `vectorized_key`.
            Defaults to `collate_keeping_sequences_as_sequences`.
        min_pxt_insert_size: Minimum number of dataset rows to accumulate before
            inserting into PixelTable. Defaults to 100.
    """

    _MINIMAL_SCHEMA: dict[str, type] = {
        "name": pxt.Required[pxt.String],
        "size": pxt.Required[pxt.Int],
    }

    def __init__(
        self,
        table_path: str,
        matcher: GoldDatasetMatchingTool | None = None,
        reducer: GoldReductionToolWithFit | None = None,
        match_key: str = "match",
        vectorized_key: str = "vectorized",
        chunk: int | None = None,
        batch_size: int = 1,
        num_workers: int = 0,
        allow_existing: bool = True,
        distribute: bool = False,
        max_batches: int | None = None,
        random_state: int | None = None,
        drop_table: bool = False,
        collate_fn: Callable | None = None,
        min_pxt_insert_size: int = 100,
    ) -> None:
        """Initialize the GoldDatasetMatcher.

        Args:
            table_path: Path to the local PixelTable table where reports are stored.
            matcher: Optional GoldDatasetMatchingTool to fit and use for comparisons.
                If None, a new GoldMMDMatchingTool is used.
            reducer: Optional GoldReductionToolWithFit fitted on the reference
                vectors and used to transform both populations.
            match_key: Column name for the JSON report. Defaults to "match".
            vectorized_key: Key containing the input vectors in each dataset batch
                or table. Defaults to "vectorized".
            chunk: Maximum number of vectors to sample without replacement from
                each population independently. If None, all vectors are used.
            batch_size: Number of rows per dataset batch. Defaults to 1.
            num_workers: Number of DataLoader workers. Defaults to 0.
            allow_existing: Whether to reuse existing report and intermediate
                tables. Defaults to True.
            distribute: Whether to use distributed processing. Defaults to False.
            max_batches: Maximum number of new batches to load per dataset and
                call. If None, all remaining batches are loaded.
            random_state: Optional integer seed for sampling and for permutations
                in the default tool. A supplied tool manages its own random state.
            drop_table: Whether to remove intermediate dataset tables after
                storing a report. Defaults to False.
            collate_fn: Optional function for collating samples into dictionaries
                of batched vectors and optional indices. If None,
                `collate_keeping_sequences_as_sequences` is used.
            min_pxt_insert_size: Minimum number of rows to buffer before inserting
                into an intermediate table. Defaults to 100.

        Raises:
            ValueError: If a column key is invalid, shared or reserved, a count
                or seed is invalid, or the reducer does not support transformation.
            NotImplementedError: If `distribute` is True.
        """
        for key in (match_key, vectorized_key):
            if not isinstance(key, str) or not key.isidentifier():
                raise ValueError("Column keys must be valid identifiers.")
        validate_scalar(
            chunk,
            "chunk",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
            allow_none=True,
        )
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
            min_pxt_insert_size,
            "min_pxt_insert_size",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            num_workers, "num_workers", kind="integer", require_nonnegative=True
        )
        validate_scalar(random_state, "random_state", kind="integer", allow_none=True)
        if reducer is not None and not reducer.supports_transform:
            raise ValueError("The reducer must support transform on new vectors.")

        if matcher is None:
            generator = None
            if random_state is not None:
                generator = torch.Generator().manual_seed(random_state)
            matcher = GoldMMDMatchingTool(generator=generator)

        self.matcher = matcher
        self.reducer = reducer
        self.match_key = match_key
        self.vectorized_key = vectorized_key
        self.chunk = chunk
        self.distribute = distribute
        self.random_state = random_state
        self._rng = Random(random_state)

        super().__init__(
            table_path=table_path,
            allow_existing=allow_existing,
            drop_table=drop_table,
            max_batches=max_batches,
            collate_fn=collate_fn,
            min_pxt_insert_size=min_pxt_insert_size,
            batch_size=batch_size,
            num_workers=num_workers,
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
                "Distributed processing is not implemented for GoldDatasetMatcher."
            )
        self._distribute = value

    def fit_detector(self, reference: Dataset | Table) -> Table:
        """Fit the matching tool on a reference population of vectors.

        If `chunk` is set, the same sample of reference vectors is used to fit
        the optional reducer and the matching tool. Subsequent comparisons reuse
        this fit until a new reference is supplied.

        Args:
            reference: Dataset or Table containing one floating vector per row
                under `vectorized_key`. Dataset batches must contain a tensor of
                shape `(batch_size, feature_dim)`. Sampling from a table requires
                unique `idx_vector` values.

        Returns:
            The full reference Table. For a Dataset, the intermediate table
            contains `idx`, `idx_vector` and `vectorized_key` and is retained even
            when `drop_table` is True.

        Raises:
            ValueError: If the reference is empty or the vectors or indices are invalid.
            RuntimeError: If `max_batches` is reached before loading completes.
                Call `fit_detector` again with the same ordered dataset to resume.
        """
        if isinstance(reference, Table):
            reference_table = reference
        else:
            reference_table, path = self._vector_table_from_dataset(reference, "fit")
            self._finish_staging(path)

        logger.info("Fitting the matching tool on the reference vectors")
        vectors = self._get_vectors_from_table(reference_table)
        if self.reducer is not None:
            self.reducer.fit(vectors)
            vectors = self.reducer.transform(vectors)

        self.matcher.fit(vectors)
        return reference_table

    def match_in_dataset(
        self,
        to_check: Dataset | Table,
        name: str | None = None,
        reference: Dataset | Table | None = None,
    ) -> GoldPxtTorchDataset:
        """Compare vector populations and return the reports as a GoldPxtTorchDataset.

        This method calls `match_in_table` to append a report, then wraps a
        snapshot of the complete history in a `GoldPxtTorchDataset`. The report
        table remains available for later comparisons even when `drop_table` is True.

        Args:
            to_check: Dataset or Table containing the vectors to compare, as
                described in `match_in_table`.
            name: Unique report name. Required for a Dataset. For a Table, the
                default is a hash of the current table state.
            reference: Optional Dataset or Table to replace the fitted reference.
                If omitted, the matching tool must already be fitted.

        Returns:
            A GoldPxtTorchDataset with one item per completed report containing
            its `name`, the full checked vector count `size` and the statistics
            under `match_key`.

        Raises:
            ValueError: If validation in `match_in_table` fails.
            RuntimeError: If more dataset batches remain after reaching `max_batches`.
        """
        match_table = self.match_in_table(to_check, name=name, reference=reference)

        return GoldPxtTorchDataset(match_table)

    def match_in_table(
        self,
        to_check: Dataset | Table,
        name: str | None = None,
        reference: Dataset | Table | None = None,
    ) -> Table:
        """Compare vector populations and store the report in a PixelTable table.

        The matching tool compares the checked vectors with the fitted reference.
        If `reference` is provided, the optional reducer and the matching tool are
        fitted on it before comparison. When `chunk` is set, each population is
        sampled independently before reduction and matching.

        A report is stored only after both populations are ready. If `max_batches`
        interrupts dataset loading, repeat the call with the same ordered inputs
        and name to reuse the rows already stored. Once a report is complete, use
        `get_match` to retrieve it or a new name to run another comparison.

        Args:
            to_check: Dataset or Table containing one floating vector per row
                under `vectorized_key`. Dataset collation must produce a tensor of
                shape `(batch_size, feature_dim)`. Missing `idx_vector` values
                default to row positions and missing `idx` values default to
                vector IDs. Sampling from a Table requires unique `idx_vector` values.
            name: Unique, nonempty report name. Required for a Dataset. For a
                Table, the default is a hash of the current table state.
            reference: Optional Dataset or Table with reference vectors in the
                same feature space. If omitted, the matching tool must be fitted.

        Returns:
            The PixelTable Table at `table_path` with one row per report. The
            primary key is `name`, `size` counts all checked vectors before
            sampling, and `match_key` contains the statistics as JSON.

        Raises:
            ValueError: If the name is missing or already used, the tool has no
                reference, the inputs or table schema are invalid, or an existing
                table cannot be reused.
            RuntimeError: If `max_batches` is reached before loading completes.
        """
        if name is None and isinstance(to_check, Table):
            name = to_check.select()._hash_result_set()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A nonempty report name is required.")

        logger.info(f"Loading the existing matching table from {self.table_path}")
        old_match_table = pxt.get_table(self.table_path, if_not_exists="ignore")
        if old_match_table is not None:
            if not self.allow_existing:
                raise ValueError(
                    f"Table at path {self.table_path} already exists and "
                    "allow_existing is set to False."
                )
            schema = old_match_table.select().schema
            if (
                set(schema) != set(self._MINIMAL_SCHEMA) | {self.match_key}
                or not isinstance(schema["name"], StringType)
                or not isinstance(schema["size"], IntType)
                or not isinstance(schema[self.match_key], JsonType)
                or get_pxt_table_primary_keys(old_match_table) != {"name"}
            ):
                raise ValueError("Incompatible history schema or primary key.")
            if old_match_table.where(old_match_table["name"] == name).count():
                raise ValueError(f"Report name {name!r} already exists.")

        if reference is None and not self.matcher.fitted:
            raise ValueError("Supply a reference or call fit_detector first.")

        check_path = None
        if isinstance(to_check, Table):
            check_table = to_check
        else:
            check_table, check_path = self._vector_table_from_dataset(
                to_check, f"check:{name}"
            )

        intermediate_tables = []
        if reference is not None and not isinstance(reference, Table):
            reference, reference_path = self._vector_table_from_dataset(
                reference, f"reference:{name}"
            )
            intermediate_tables.append(self._finish_staging(reference_path))
        if check_path is not None:
            intermediate_tables.append(self._finish_staging(check_path))

        if reference is not None:
            self.fit_detector(reference)

        if self.distribute:
            match_table = self._distributed_match(check_table, old_match_table, name)
        else:
            match_table = self._sequential_match(check_table, old_match_table, name)

        if self.drop_table:
            for path in intermediate_tables:
                pxt.drop_table(path)

        logger.info(
            f"Stored report {name!r} in the matching table at {self.table_path}"
        )
        return match_table

    def _vector_table_from_dataset(
        self, dataset: Dataset, scope: str
    ) -> tuple[Table, str]:
        """Create or resume an intermediate vector table for an ordered dataset.

        Args:
            dataset: Source dataset containing one vector per item.
            scope: Identifies the input and report so that the reference and
                checked datasets can resume independently.

        Returns:
            The populated vector table and its path for resuming the operation.
        """
        path = f"{self.table_path}_vectors_{sha256(scope.encode()).hexdigest()[:20]}"
        marker = f"GoldDatasetMatcher {self.table_path} {scope}"
        logger.info(f"Loading the existing vector table from {path}")
        vector_table = pxt.get_table(path, if_not_exists="ignore")
        if vector_table is not None:
            if (
                not self.allow_existing
                or vector_table.get_metadata()["comment"] != marker
            ):
                raise ValueError(f"Cannot reuse existing staging table {path}.")
            check_pxt_table_has_primary_key(vector_table, {"idx_vector"})
            validate_vector_column(vector_table, self.vectorized_key)

        vector_table = self._add_rows_to_vector_table_from_dataset(
            dataset, vector_table, path, marker
        )
        return vector_table, path

    def _add_rows_to_vector_table_from_dataset(
        self,
        dataset: Dataset,
        vector_table: Table | None,
        path: str,
        marker: str,
    ) -> Table:
        """Load the remaining dataset rows in batches and persist their vectors.

        The first batch determines the array width without reading any sample
        twice. Map-style datasets resume at the first missing row. Iterable
        datasets replay the stored prefix and skip it before inserting new rows.

        Args:
            dataset: Source dataset in the same order as any previously loaded rows.
            vector_table: Existing intermediate table, or None for a new input.
            path: Path at which to create a new vector table.
            marker: Table comment identifying the input for subsequent calls.

        Returns:
            The complete vector table with one row per `idx_vector`.

        Raises:
            ValueError: If the dataset is empty or the vectors or indices are invalid.
            RuntimeError: If more rows remain after processing `max_batches`.
        """
        start = vector_table.count() if vector_table is not None else 0
        iterable = isinstance(dataset, IterableDataset)
        truncated = False
        if not iterable and isinstance(dataset, Sized):
            end = len(dataset)
            if self.max_batches is not None:
                limit = start + self.batch_size * self.max_batches
                truncated = limit < end
                end = min(limit, end)
            if start or truncated:
                dataset = Subset(dataset, range(start, end))

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )
        ready_to_insert: list[dict[str, Any]] = []
        offset = start
        skip = start if iterable else 0
        processed = 0

        for batch in tqdm(
            dataloader,
            desc="Initializing rows for the matching vector table",
        ):
            vectors = batch[self.vectorized_key]
            validate_batched_tensor(
                vectors, 2, None, self.vectorized_key, kind="floating"
            )
            if skip >= len(vectors):
                skip -= len(vectors)
                continue
            if self.max_batches is not None and processed >= self.max_batches:
                truncated = True
                break

            if vector_table is None:
                create_pxt_dirs_for_path(path)
                vector_table = pxt.create_table(
                    path,
                    schema={
                        "idx": pxt.Required[pxt.Int],
                        "idx_vector": pxt.Required[pxt.Int],
                        self.vectorized_key: pxt.Array[(vectors.shape[1],), pxt.Float],  # type: ignore[misc]
                    },
                    primary_key="idx_vector",
                    comment=marker,
                )
                assert vector_table is not None

            vector_ids = batch.get(
                "idx_vector", range(offset - skip, offset - skip + len(vectors))
            )
            sample_ids = batch.get("idx", vector_ids)
            rows: dict[str, Any] = {}
            for key, values in (("idx_vector", vector_ids), ("idx", sample_ids)):
                indices = torch.as_tensor(values)
                validate_batched_tensor(indices, 1, len(vectors), key, kind="integer")
                rows[key] = indices[skip:]
            rows[self.vectorized_key] = vectors[skip:].detach().cpu().float().numpy()

            batch_as_list = make_batch_ready_for_table(
                rows, ["idx", self.vectorized_key], "idx_vector"
            )
            ready_to_insert.extend(batch_as_list)
            if len(ready_to_insert) >= self.min_pxt_insert_size:
                vector_table.insert(ready_to_insert)
                ready_to_insert = []

            offset += len(vectors) - skip
            skip = 0
            processed += 1

        if vector_table is None:
            raise ValueError("Cannot compare an empty dataset.")
        if ready_to_insert:
            vector_table.insert(ready_to_insert)

        if truncated:
            raise RuntimeError(
                "max_batches reached before staging completed. Resume with the same input."
            )
        return vector_table

    @staticmethod
    def _finish_staging(path: str) -> str:
        """Keep completed vectors outside the namespace for interrupted runs."""
        completed = f"{path}_{uuid4().hex}"
        pxt.move(path, completed)
        return completed

    def _get_vectors_from_table(self, table: Table) -> torch.Tensor:
        """Read a population of vectors, sampling without replacement if needed.

        Args:
            table: Reference or checked table containing one vector per row.

        Returns:
            A floating tensor of shape `(num_vectors, feature_dim)`, with at
            most `chunk` rows when a limit is configured.
        """
        validate_vector_column(table, self.vectorized_key)
        count = table.count()
        if not count:
            raise ValueError("Cannot compare an empty table.")
        query = table.select(table[self.vectorized_key])
        if self.chunk is not None and count > self.chunk:
            if "idx_vector" not in table.columns():
                raise ValueError("Sampling requires unique idx_vector IDs.")
            ids = [
                r["idx_vector"]
                for r in table.select(table.idx_vector)
                .order_by(table.idx_vector)
                .collect()
            ]
            if len(set(ids)) != count or None in ids:
                raise ValueError("Sampling requires unique idx_vector IDs.")
            query = query.where(
                table.idx_vector.isin(self._rng.sample(ids, self.chunk))
            )
        x = torch.from_numpy(
            np.stack([row[self.vectorized_key] for row in query.collect()])
        )
        validate_batched_tensor(x, 2, None, self.vectorized_key, kind="floating")
        return x

    def _distributed_match(
        self, to_check: Table, old_match_table: Table | None, name: str
    ) -> Table:
        """Run distributed matching (not implemented).

        Args:
            to_check: Table containing the vectors to compare.
            old_match_table: Existing report history, if any.
            name: Name of the new report.

        Raises:
            NotImplementedError: Always raised as distributed matching is not implemented.
        """
        raise NotImplementedError("Distributed matching is not implemented yet.")

    def _sequential_match(
        self, to_check: Table, old_match_table: Table | None, name: str
    ) -> Table:
        """Compare the checked population with the fitted reference sequentially.

        Args:
            to_check: Table containing the vectors to compare.
            old_match_table: Existing report history, if any.
            name: Name of the new report.

        Returns:
            The matching table with the completed report appended.
        """
        vectors = self._get_vectors_from_table(to_check)
        if self.reducer is not None:
            vectors = self.reducer.transform(vectors)

        result = self.matcher.match(vectors)

        minimal_schema = self._MINIMAL_SCHEMA.copy()
        minimal_schema[self.match_key] = pxt.Json
        match_table = get_valid_table(
            table=old_match_table if old_match_table is not None else self.table_path,
            minimal_schema=minimal_schema,
            primary_key="name",
        )
        match_table.insert(
            [{"name": name, "size": to_check.count(), self.match_key: result}]
        )

        return match_table

    def get_match(self, name: str) -> dict[str, float]:
        """Retrieve the matching statistics for a completed comparison.

        Args:
            name: Name of a report stored in the table at `table_path`.

        Returns:
            The dictionary of statistics stored under `match_key`. The default
            matching tool returns `mmd2` and `p_value`.

        Raises:
            ValueError: If the report table or the named report does not exist.
        """
        match_table = pxt.get_table(self.table_path, if_not_exists="ignore")
        if match_table is not None:
            for row in match_table.where(match_table["name"] == name).collect():
                return row[self.match_key]
        raise ValueError(f"Unknown report name {name!r}.")
