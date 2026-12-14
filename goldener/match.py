"""Compare distributions of vectors produced by goldener.vectorize.GoldVectorizer.

- `GoldDatasetMatchingTool` fits a reference population and compares a query tensor.
- `GoldMMDMatchingTool` tests for distribution shift by permuting group membership.
- `GoldDatasetMatcher` reads datasets or tables and stores one report per comparison.
"""

from abc import ABC, abstractmethod
from collections.abc import Sized
from hashlib import sha256
from random import Random
from typing import Any, Callable
from uuid import uuid4

import numpy as np
import pixeltable as pxt
import torch
from pixeltable.catalog import Table
from pixeltable.type_system import IntType, JsonType, StringType
from torch.utils.data import DataLoader, Dataset, IterableDataset, Subset

from goldener.distance import DistanceType
from goldener.do import GoldDoerWithTable
from goldener.pxt_utils import (
    GoldPxtTorchDataset,
    create_pxt_dirs_for_path,
    get_pxt_table_primary_keys,
    get_valid_table,
    make_batch_ready_for_table,
    validate_vector_column,
)
from goldener.reduce import GoldReductionToolWithFit
from goldener.utils import validate_batched_tensor, validate_scalar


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
        if not isinstance(distance, DistanceType):
            raise ValueError("distance must be a DistanceType.")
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
    def detect(self, x: torch.Tensor) -> dict[str, float]:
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
    distance. Choose the scale of Euclidean features accordingly. The pooled
    kernel requires quadratic memory in the combined number of rows.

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
        random_state: int | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        """Configure the permutation test.

        Args:
            distance: Metric for the kernel.
            device: Computation device.
            n_permutations: Positive permutation count.
            random_state: Optional seed for a local generator.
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
        validate_scalar(random_state, "random_state", kind="integer", allow_none=True)
        if generator is not None and random_state is not None:
            raise ValueError("Specify only one of random_state and generator.")
        self.n_permutations = n_permutations
        self._generator = generator if generator is not None else torch.Generator()
        if random_state is not None:
            self._generator.manual_seed(random_state)
        elif generator is None:
            self._generator.seed()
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

    def _vectors(self, x: torch.Tensor) -> torch.Tensor:
        validate_batched_tensor(x, 2, None, "x", kind="floating")
        dtype = torch.float32 if self.device.type == "mps" else torch.float64
        return x.detach().to(self.device, dtype=dtype)

    def fit(self, x: torch.Tensor) -> None:
        """Store an independent reference copy.

        Args:
            x: Nonempty finite floating matrix with one vector per row.

        Raises:
            ValueError: If the reference matrix is invalid.
        """
        self._reference = self._vectors(x).clone()

    def detect(self, x: torch.Tensor) -> dict[str, float]:
        """Test equality of distributions by shuffling the pooled group labels.

        Args:
            x: Nonempty finite floating matrix with the fitted feature width.

        Returns:
            `mmd2` and a one-sided `p_value` counting ties and including the
            observed assignment. Exchangeability under the null is required.

        Raises:
            ValueError: If unfitted or given an invalid query matrix.
        """
        if self._reference is None:
            raise ValueError("Call fit before detect.")
        query = self._vectors(x)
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


def _table_state_name(table: Table) -> str:
    """Use the versioned query hash used by Pixeltable's PyTorch export."""
    return table.select()._hash_result_set()


class GoldDatasetMatcher(GoldDoerWithTable):
    """Compare vector populations and append named reports to local Pixeltable history.

    Input tables and PyTorch datasets supply one floating vector per row. Dataset
    batches are staged as arrays with unique `idx_vector` (default row position)
    and sample `idx` (default vector ID). Resume an interrupted call with the same
    ordered input and name. Completed report names are unique. History stores
    `name`, full checked vector count `size`, and one JSON result per comparison.
    Fitted state lives in memory. A fresh instance needs a reference or fitted tool.

    Attributes:
        table_path: History table path.
        matcher: Tensor comparison tool, by default a fresh `GoldMMDMatchingTool`.
        reducer: Optional reducer fitted only on reference vectors.
        match_key: JSON column, default "match".
        vectorized_key: Input vector column, default "vectorized".
        chunk: Optional positive limit on vectors sampled uniformly without
            replacement from each population separately. By default use all rows.
        batch_size: Dataset rows per batch, default 1.
        num_workers: Dataset loader worker count, default 0.
        collate_fn: Dataset collation, preserving sequences by default.
        min_pxt_insert_size: Buffered staging row threshold, default 100.
        allow_existing: Allow existing history and resumed staging, default True.
        drop_table: Remove owned staging tables after reporting, default False.
        max_batches: Optional limit on new batches per dataset and call.
        distribute: Only False is supported.
    """

    _MINIMAL_SCHEMA = {"name": pxt.Required[pxt.String], "size": pxt.Required[pxt.Int]}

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
        """Configure population matching.

        Args:
            table_path: Path of the cumulative report table.
            matcher: Optional test implementation.
            reducer: Optional fitted-transform capable reducer.
            match_key: Result column.
            vectorized_key: Column of input vectors.
            chunk: Maximum sampled rows per population.
            batch_size: Rows per dataset batch.
            num_workers: Dataset loader worker count.
            allow_existing: Permit reuse of existing tables.
            distribute: Reserved for distributed execution.
            max_batches: Staging batch limit per input and call.
            random_state: Seed for sampling and the default test.
            drop_table: Clean up temporary datasets after successful comparison.
            collate_fn: Custom dictionary collation function.
            min_pxt_insert_size: Staging insert threshold.

        Raises:
            ValueError: For invalid keys, counts or reducer capabilities.
            NotImplementedError: For distributed execution.
        """
        self.match_key = match_key
        self.vectorized_key = vectorized_key
        for key in (match_key, vectorized_key):
            if not isinstance(key, str) or not key.isidentifier():
                raise ValueError("Column keys must be valid identifiers.")
        super().__init__(
            table_path,
            allow_existing,
            drop_table,
            max_batches,
            collate_fn,
            min_pxt_insert_size=min_pxt_insert_size,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        self.distribute = distribute
        for name, value in (
            ("chunk", chunk),
            ("max_batches", max_batches),
            ("batch_size", batch_size),
            ("min_pxt_insert_size", min_pxt_insert_size),
            ("num_workers", num_workers),
        ):
            validate_scalar(
                value,
                name,
                kind="integer",
                allow_none=name in ("chunk", "max_batches"),
                require_nonnegative=True,
                allow_zero=name == "num_workers",
            )
        validate_scalar(random_state, "random_state", kind="integer", allow_none=True)
        if reducer is not None and not reducer.supports_transform:
            raise ValueError("The reducer must support transform on new vectors.")
        self.matcher = (
            matcher
            if matcher is not None
            else GoldMMDMatchingTool(random_state=random_state)
        )
        self.reducer = reducer
        self.chunk = chunk
        self._rng = Random(random_state)

    @property
    def distribute(self) -> bool:
        """Whether distributed execution is enabled."""
        return False

    @distribute.setter
    def distribute(self, value: bool) -> None:
        if value:
            raise NotImplementedError("Distributed matching is unsupported.")

    def _stage(self, source: Dataset, scope: str) -> tuple[Table, str]:
        """Resume an ordered dataset at its persisted row count."""
        path = f"{self.table_path}_vectors_{sha256(scope.encode()).hexdigest()[:20]}"
        marker = f"GoldDatasetMatcher {self.table_path} {scope}"
        table = pxt.get_table(path, if_not_exists="ignore")
        if table is not None:
            if not self.allow_existing or table.get_metadata()["comment"] != marker:
                raise ValueError(f"Cannot reuse existing staging table {path}.")
            validate_vector_column(table, self.vectorized_key)
        start = table.count() if table is not None else 0
        iterable = isinstance(source, IterableDataset)
        truncated = False
        if not iterable and isinstance(source, Sized):
            end = len(source)
            if self.max_batches is not None:
                limit = start + self.batch_size * self.max_batches
                truncated = limit < end
                end = min(limit, end)
            if start or truncated:
                source = Subset(source, range(start, end))
        loader = DataLoader(
            source,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
        )
        pending: list[dict[str, Any]] = []
        offset = start
        skip = start if iterable else 0
        processed = 0
        for batch in loader:
            x = batch[self.vectorized_key]
            validate_batched_tensor(x, 2, None, self.vectorized_key, kind="floating")
            if skip >= len(x):
                skip -= len(x)
                continue
            if self.max_batches is not None and processed >= self.max_batches:
                truncated = True
                break
            if table is None:
                create_pxt_dirs_for_path(path)
                table = pxt.create_table(
                    path,
                    schema={
                        "idx": pxt.Required[pxt.Int],
                        "idx_vector": pxt.Required[pxt.Int],
                        self.vectorized_key: pxt.Array[(x.shape[1],), pxt.Float],  # type: ignore[misc]
                    },
                    primary_key="idx_vector",
                    comment=marker,
                )
                assert table is not None
            ids = batch.get("idx_vector", range(offset - skip, offset - skip + len(x)))
            rows = {}
            for key, values in (("idx_vector", ids), ("idx", batch.get("idx", ids))):
                indices = torch.as_tensor(values)
                validate_batched_tensor(indices, 1, len(x), key, kind="integer")
                rows[key] = indices[skip:]
            rows[self.vectorized_key] = x[skip:].detach().cpu().float().numpy()
            pending.extend(
                make_batch_ready_for_table(
                    rows, ["idx", self.vectorized_key], "idx_vector"
                )
            )
            offset += len(x) - skip
            skip = 0
            processed += 1
            if len(pending) >= self.min_pxt_insert_size:
                table.insert(pending)
                pending.clear()
        if table is None:
            raise ValueError("Cannot compare an empty dataset.")
        if pending:
            table.insert(pending)
        if truncated:
            raise RuntimeError(
                "max_batches reached before staging completed. Resume with the same input."
            )
        return table, path

    @staticmethod
    def _finish_staging(path: str) -> str:
        """Keep completed vectors outside the namespace for interrupted runs."""
        completed = f"{path}_{uuid4().hex}"
        pxt.move(path, completed)
        return completed

    def _vectors(self, table: Table) -> torch.Tensor:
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

    def _fit(self, table: Table) -> None:
        x = self._vectors(table)
        if self.reducer is not None:
            self.reducer.fit(x)
            x = self.reducer.transform(x)
        self.matcher.fit(x)

    def fit_detector(self, reference: Dataset | Table) -> Table:
        """Fit the reducer and test on a reference population.

        Args:
            reference: Dataset or table with reference vectors.

        Returns:
            The complete input table or a retained dataset staging table.

        Raises:
            RuntimeError: If more staging batches remain to be processed.
        """
        if isinstance(reference, Table):
            table = reference
        else:
            table, path = self._stage(reference, "fit")
            self._finish_staging(path)
        self._fit(table)
        return table

    def _history(self) -> Table | None:
        table = pxt.get_table(self.table_path, if_not_exists="ignore")
        if table is not None:
            if not self.allow_existing:
                raise ValueError(
                    "History already exists while allow_existing is False."
                )
            schema = table.select().schema
            if (
                set(schema) != {"name", "size", self.match_key}
                or not isinstance(schema["name"], StringType)
                or not isinstance(schema["size"], IntType)
                or not isinstance(schema[self.match_key], JsonType)
                or get_pxt_table_primary_keys(table) != {"name"}
            ):
                raise ValueError("Incompatible history schema or primary key.")
        return table

    def match_in_table(
        self,
        to_check: Dataset | Table,
        name: str | None = None,
        reference: Dataset | Table | None = None,
    ) -> Table:
        """Append a comparison after both populations are ready.

        Args:
            to_check: Dataset or table containing the new vectors.
            name: Unique report name, defaulting to the table state hash for tables.
            reference: Optional replacement reference. Required before initial fit.

        Returns:
            Cumulative history table.

        Raises:
            ValueError: For an invalid name, missing fit or incompatible history.
            RuntimeError: When staging needs another call with the same inputs.
        """
        if name is None and isinstance(to_check, Table):
            name = _table_state_name(to_check)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A nonempty report name is required.")
        history = self._history()
        if history is not None and history.where(history["name"] == name).count():
            raise ValueError(f"Report name {name!r} already exists.")
        if reference is None and not self.matcher.fitted:
            raise ValueError("Supply a reference or call fit_detector first.")
        checked, check_path = (
            (to_check, None)
            if isinstance(to_check, Table)
            else self._stage(to_check, "check:" + name)
        )
        owned = []
        if reference is not None and not isinstance(reference, Table):
            reference, ref_path = self._stage(reference, "reference:" + name)
            owned.append(self._finish_staging(ref_path))
        if check_path is not None:
            owned.append(self._finish_staging(check_path))
        if reference is not None:
            self._fit(reference)
        x = self._vectors(checked)
        if self.reducer is not None:
            x = self.reducer.transform(x)
        result = self.matcher.detect(x)
        if history is None:
            history = get_valid_table(
                self.table_path,
                self._MINIMAL_SCHEMA | {self.match_key: pxt.Json},
                primary_key="name",
            )
        history.insert(
            [{"name": name, "size": checked.count(), self.match_key: result}]
        )
        if self.drop_table:
            for path in owned:
                pxt.drop_table(path)
        return history

    def match_in_dataset(
        self,
        to_check: Dataset | Table,
        name: str | None = None,
        reference: Dataset | Table | None = None,
    ) -> GoldPxtTorchDataset:
        """Compare populations as in `match_in_table` and snapshot the history.

        Args:
            to_check: Dataset or table of new vectors.
            name: Unique name, required for datasets.
            reference: Optional replacement reference.

        Returns:
            A PyTorch dataset containing all completed reports.
        """
        return GoldPxtTorchDataset(self.match_in_table(to_check, name, reference))

    def get_match(self, name: str) -> dict[str, float]:
        """Look up a completed comparison.

        Args:
            name: Stored report name.

        Returns:
            The tool's statistics for this comparison.

        Raises:
            ValueError: If the report does not exist.
        """
        history = pxt.get_table(self.table_path, if_not_exists="ignore")
        if history is not None:
            for row in history.where(history["name"] == name).collect():
                return row[self.match_key]
        raise ValueError(f"Unknown report name {name!r}.")
