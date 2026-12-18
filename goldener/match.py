"""Compare distributions of vectors produced by goldener.vectorize.GoldVectorizer.

Matching checks whether a query population of vectors, such as new production data,
a split or a selection, follows the same distribution as a reference population,
such as the training set. It compares whole populations rather than scoring
individual samples.

- `GoldDatasetMatchingTool` is the abstract interface of tensor tools that fit a
  reference population and compare a query population to it.
- `GoldMMDMatchingTool` tests for distribution shift with the squared maximum mean
  discrepancy and a permutation test on the pooled group memberships.
"""

from abc import ABC, abstractmethod

import torch

from goldener.distance import DistanceType
from goldener.utils import validate_batched_tensor, validate_scalar


class GoldDatasetMatchingTool(ABC):
    """Compare a query population to a fitted reference in a shared feature space.

    Attributes:
        distance: Metric for comparing vectors, defaulting to cosine distance.
        distance_func: Pairwise distance function associated with `distance`.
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
        self.distance_func = distance.distance_function
        self.device = torch.device(device)

    @property
    @abstractmethod
    def fitted(self) -> bool:
        """Whether the tool has a fitted reference."""

    @abstractmethod
    def fit(self, x: torch.Tensor) -> None:
        """Fit the tool on a reference population of vectors.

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

    `fit` stores a copy of the reference vectors. `match` pools them with the query
    vectors and computes the biased MMD² between both groups, which is always
    nonnegative. It then reassigns the pooled vectors to random groups of the same
    sizes `n_permutations` times. The p-value is the share of assignments, including
    the observed one, whose MMD² is at least the observed MMD². It is valid when the
    vectors are exchangeable under the null hypothesis of identical distributions.

    The kernel is exp(-distance) for cosine and exp(-distance² / 2) for Euclidean
    distance. With Euclidean distance, vectors with a large scale make the kernel
    underflow to zero between distinct vectors, and the test loses power.

    The pooled kernel requires quadratic memory in the combined number of rows.

    Attributes:
        distance: Metric used by the kernel, defaulting to cosine distance.
        distance_func: Pairwise distance function associated with `distance`.
        device: Device for reference storage and kernel calculations (default CPU).
        n_permutations: Number of random group assignments, default 99. The
            smallest reachable p-value is `1 / (n_permutations + 1)`.
        tolerance_factor: Multiple of the kernel dtype machine epsilon under which
            a permuted MMD² is counted as tied with the observed MMD², default 64.
        generator: Generator drawing the permutations, advanced by each `match` call.
    """

    def __init__(
        self,
        distance: DistanceType = DistanceType.COSINE,
        device: torch.device | str = "cpu",
        n_permutations: int = 99,
        tolerance_factor: float = 64,
        generator: torch.Generator | None = None,
    ) -> None:
        """Configure the permutation test.

        Args:
            distance: Metric for the kernel.
            device: Computation device.
            n_permutations: Positive permutation count.
            tolerance_factor: Positive multiple of the machine epsilon used to
                count floating-point ties with the observed MMD².
            generator: Optional caller-owned generator advanced by matching.
                If None, a new unseeded generator is created.

        Raises:
            ValueError: If `n_permutations` or `tolerance_factor` is not positive.
        """
        super().__init__(distance, device)
        validate_scalar(
            n_permutations,
            "n_permutations",
            kind="integer",
            require_nonnegative=True,
            allow_zero=False,
        )
        validate_scalar(
            tolerance_factor,
            "tolerance_factor",
            kind="real",
            require_nonnegative=True,
            allow_zero=False,
        )
        self.n_permutations = n_permutations
        self.tolerance_factor = tolerance_factor
        self.generator = generator if generator is not None else torch.Generator()

        self._reference: torch.Tensor | None = None

    @property
    def random_state(self) -> torch.Tensor:
        """Return an independent snapshot without drawing a permutation."""
        return self.generator.get_state().clone()

    def update_random_state(self, state: torch.Tensor) -> None:
        """Restore the permutation generator.

        Args:
            state: A previous `random_state` snapshot.
        """
        self.generator.set_state(state)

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
        self._reference = x.detach().clone().to(self.device)

    def compute_kernel(self, pooled: torch.Tensor) -> torch.Tensor:
        """Compute the kernel matrix between all pairs of pooled vectors.

        Args:
            pooled: Vectors shaped `(num_vectors, feature_dim)`.
            distance: Metric defining the kernel: exp(-distance) for cosine and
                exp(-distance² / 2) for Euclidean distance.

        Returns:
            Symmetric kernel matrix shaped `(num_vectors, num_vectors)`.
        """
        kernel = self.distance_func(pooled, pooled)
        if self.distance == DistanceType.EUCLIDEAN:
            kernel.square_().mul_(0.5)
        return kernel.neg_().exp_()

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
            raise ValueError("Call fit before match.")

        validate_batched_tensor(x, 2, None, "x", kind="floating")
        query = x.detach().to(self.device)

        assert self._reference is not None  # for mypy
        if query.shape[1] != self._reference.shape[1]:
            raise ValueError("Query and reference must have the same feature width.")

        pooled = torch.cat((self._reference, query))
        kernel = self.compute_kernel(pooled)

        # MMD² = mean(K_rr) + mean(K_qq) - 2 mean(K_rq) = wᵀ K w, with weights
        # 1 / n_r on reference rows and -1 / n_q on query rows. Row 0 holds the
        # observed assignment, the others hold random assignments.
        n_r = len(self._reference)
        n_q = len(query)
        weights = pooled.new_full((self.n_permutations + 1, len(pooled)), -1 / n_q)
        weights[0, :n_r] = 1 / n_r
        for row in weights[1:]:
            indices = torch.randperm(
                len(pooled), generator=self.generator, device=self.generator.device
            )
            row[indices[:n_r].to(self.device)] = 1 / n_r

        statistics = ((weights @ kernel) * weights).sum(dim=1).clamp_min_(0)
        observed = statistics[0]
        tolerance = self.tolerance_factor * torch.finfo(kernel.dtype).eps
        count = (statistics[1:] >= observed - tolerance).sum().item()
        return {
            "mmd2": observed.item(),
            "p_value": (1 + count) / (1 + self.n_permutations),
        }
