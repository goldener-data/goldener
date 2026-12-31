"""Generic utilities shared by the Goldener features.

This module gathers helpers to validate inputs (shapes, sampling sizes, types), to compute sampling counts from
ratios and to distribute them among chunks, and to filter or transform batches (e.g. binarizing multiple targets,
or splitting multilabel samples into independent labels).
"""

import math
from collections import defaultdict
from numbers import Integral, Real
from typing import Any, Iterable, Literal, TypeVar

import torch

from goldener.torch_utils import get_unique_values_in_tensor


def validate_scalar(
    value: object,
    name: str,
    *,
    kind: Literal["integer", "real"],
    allow_none: bool = False,
    require_nonnegative: bool = False,
    allow_zero: bool = True,
) -> None:
    """Validate a numeric scalar with optional constraints on its value.

    Args:
        value: Scalar to validate. Booleans are not accepted.
        name: Parameter name included in the error message.
        kind: Whether to require a Python integer or a finite real number.
            Integer-valued floats are only accepted with `kind="real"`.
        allow_none: Whether `None` is also valid. Defaults to `False`.
        require_nonnegative: Whether negative values are invalid. Defaults to
            `False`.
        allow_zero: Whether zero is valid. Defaults to `True`. Set to `False`
            with `require_nonnegative=True` to require a positive value.

    Raises:
        ValueError: If the kind is unsupported or the value fails the type,
            finiteness, or range checks.
    """
    if kind not in ("integer", "real"):
        raise ValueError(f"Unsupported scalar kind: {kind!r}.")

    if value is None and allow_none:
        return

    if require_nonnegative:
        requirement = " nonnegative" if allow_zero else " positive"
    elif not allow_zero:
        requirement = " nonzero"
    else:
        requirement = ""

    suffix = " or None" if allow_none else ""
    if kind == "integer":
        article = "a" if requirement else "an"
        message = f"{name} must be {article}{requirement} integer{suffix}."
    else:
        constraint = f" and{requirement}" if requirement else ""
        message = f"{name} must be finite{constraint}{suffix}."

    if isinstance(value, bool):
        raise ValueError(message)

    if kind == "integer":
        if not isinstance(value, int):
            raise ValueError(message)
    elif not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(message)

    if (require_nonnegative and value < 0) or (not allow_zero and value == 0):
        raise ValueError(message)


_UNSIGNED_INTEGER_DTYPES = (
    torch.uint8,
    *(
        getattr(torch, dtype)
        for dtype in ("uint16", "uint32", "uint64")
        if hasattr(torch, dtype)
    ),
)
_INTEGER_DTYPES = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    *_UNSIGNED_INTEGER_DTYPES,
)


def to_index(value: object, name: str) -> int:
    """Convert a sample or vector identifier to a Python integer.

    Negative identifiers are valid. Values are never truncated or parsed, so
    that two different identifiers cannot end up designating the same element.

    Args:
        value: Identifier to convert. It can be a Python or NumPy integer, or an
            integer tensor with exactly one element. Booleans, floats (even
            integer-valued), and strings are not accepted.
        name: Identifier name included in the error message.

    Returns:
        The identifier as a Python integer.

    Raises:
        ValueError: If the value is not a single integer.
    """
    if isinstance(value, torch.Tensor):
        if value.dtype in _INTEGER_DTYPES and value.numel() == 1:
            return int(value.item())
    elif not isinstance(value, bool) and isinstance(value, Integral):
        return int(value)

    raise ValueError(f"{name} must be an integer; got {value!r}.")


def validate_batched_tensor(
    tensor: torch.Tensor | None,
    dim: int,
    batch_size: int | None,
    name: str,
    *,
    kind: Literal["integer", "floating"],
    allow_none: bool = False,
    require_nonnegative: bool = False,
    allow_zero: bool = True,
    channel_size: int | None = None,
) -> torch.Tensor | None:
    """Validate a tensor with a fixed rank and optional leading size.

    Every dimension must have positive length. Floating tensors are also
    checked for NaN and infinity.

    Args:
        tensor: Tensor to validate. Booleans are not accepted.
        dim: Required number of dimensions, at least one.
        batch_size: Required size of dimension 0, or `None` to skip this check.
        name: Argument name included in error messages.
        kind: Whether to require an integer or floating tensor.
        allow_none: Whether `None` is returned unchanged. Defaults to `False`.
        require_nonnegative: Whether negative values are invalid. Defaults to
            `False`.
        allow_zero: Whether zero is valid. Defaults to `True`. Set to `False`
            with `require_nonnegative=True` to require positive values.
        channel_size: Required size of dimension 1, or `None` to skip this
            check. It must be a positive integer and can only be used with
            tensors of at least two dimensions.

    Returns:
        The validated tensor, or `None` if allowed and supplied.

    Raises:
        ValueError: If the kind is unsupported, the tensor is missing when
            required, or its dtype, shape, or values violate the constraints.
    """
    if kind not in ("integer", "floating"):
        raise ValueError(f"Unsupported tensor kind: {kind!r}.")

    if tensor is None:
        if allow_none:
            return None
        raise ValueError(f"{name} is required.")

    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim == 0
        or tensor.ndim != dim
        or (
            not tensor.is_floating_point()
            if kind == "floating"
            else tensor.dtype not in _INTEGER_DTYPES
        )
    ):
        shape = getattr(tensor, "shape", None)
        dtype = getattr(tensor, "dtype", type(tensor).__name__)
        raise ValueError(
            f"{name} must be a {dim}D {kind} tensor; "
            f"got shape {shape} and dtype {dtype}."
        )

    if 0 in tensor.shape:
        raise ValueError(f"{name} must have positive length along every dimension.")

    if batch_size is not None and tensor.shape[0] != batch_size:
        raise ValueError(
            f"{name} must contain one entry per row; "
            f"got {tensor.shape[0]} entries for {batch_size} rows."
        )

    if channel_size is not None:
        if tensor.ndim < 2:
            raise ValueError(
                f"{name} must have a channel dimension to check; "
                f"got a {tensor.ndim}D tensor."
            )
        if tensor.shape[1] != channel_size:
            raise ValueError(
                f"{name} must have {channel_size} channel(s); got {tensor.shape[1]}."
            )

    if kind == "floating" and not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values.")

    if require_nonnegative and tensor.dtype not in _UNSIGNED_INTEGER_DTYPES:
        invalid = tensor < 0 if allow_zero else tensor <= 0
        if invalid.any():
            requirement = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{name} must contain only {requirement} values.")
    elif not allow_zero and (tensor == 0).any():
        requirement = "positive" if require_nonnegative else "nonzero"
        raise ValueError(f"{name} must contain only {requirement} values.")

    return tensor


def check_x_and_y_shapes(x_shape: tuple[int, ...], y_shape: tuple[int, ...]) -> None:
    """Check compatibility of shapes of x and y tensors.

    Args:
        x_shape: Shape of the input tensor x.
        y_shape: Shape of the target tensor y.

    Raises:
        ValueError: If the shapes are incompatible. See the conditions below for details.
    Conditions:
        - If x is 1D, x and y must have the same shape.
        - If x is 2D or more, y must have a channel dimension of 1 (i.e., y_shape[1] == 1).
        - If y has a batch size greater than 1 (i.e., y_shape[0] > 1), x and y must have the same batch size (i.e., x_shape[0] == y_shape[0]).
        - If x has more than 2 dimensions, the additional (after channel) dimensions of x and y must match.
    """

    if len(x_shape) == 1:
        if x_shape != y_shape:
            raise ValueError("x and y must have the same shape when x is 1D")
    else:
        if y_shape[1] != 1:
            raise ValueError(
                "x and y must have the same channel dimension when x is 2D"
            )

        batch_y = y_shape[0]
        if batch_y > 1 and x_shape[0] != batch_y:
            raise ValueError(
                "x and y must have the same batch size when y batch size > 1"
            )

        if len(x_shape) > 2 and x_shape[2:] != y_shape[2:]:
            raise ValueError(
                "x and y must have compatible shapes when x is more than 2D"
            )


def get_ratio_list_sum(ratios: list[float]) -> float:
    """Get the sum of a list of ratios and validate it (total between 0 and 1).

    Args:
        ratios: A list of float ratios.

    Returns:
        The sum of the ratios.

    Raises:
        ValueError: If the sum of the ratios is not greater than 0 and at most 1.
    """
    ratio_sum = sum(ratios)
    if not all(ratio >= 0 for ratio in ratios):
        raise ValueError("Ratios must be non-negative.")

    if not (0 < ratio_sum <= 1.0):
        raise ValueError("Sum of ratios must be 1.0.")

    return ratio_sum


def get_ratios_for_counts(counts: list[int]) -> list[float]:
    """Get ratios for a list of counts.

    Args:
        counts: A list of integer counts.

    Returns:
        A list of float ratios corresponding to the input counts.

    Raises:
        ValueError: If `counts` is an empty list or if the total count is zero.
    """
    if len(counts) == 0:
        raise ValueError("Counts list cannot be empty.")

    if len(counts) == 1:
        return [1.0]  # single count gets all the ratio

    total = sum(counts)
    if total == 0:
        raise ValueError("Total count must be greater than 0.")

    first_ratios = [count / total for count in counts[:-1]]

    return first_ratios + [
        1.0 - sum(first_ratios)
    ]  # ensure the last ratio is adjusted to sum to 1.0


def split_sampling_among_chunks(to_split: int, chunk_sizes: list[int]) -> list[int]:
    """Split a total sampling count among chunks based on their sizes.

    Args:
        to_split: The total number of samples to split among the chunks.
        chunk_sizes: A list of integers representing the sizes of each chunk.

    Returns:
        A list of integers representing the number of samples to draw from each chunk, summing up to to_split.

    Raises:
        ValueError: If the input parameters are invalid. See the conditions below for details.
    Conditions:
        - At least one chunk size must be provided.
        - If only one chunk size is provided, to_split must not be greater than that chunk size.
        - The total size of the chunks must be greater than 0.
    """
    if len(chunk_sizes) == 0:
        raise ValueError("At least one chunk size is required to split the sampling")

    if len(chunk_sizes) == 1:
        if to_split > chunk_sizes[0]:
            raise ValueError(
                f"Split count {to_split} cannot be greater than chunk size {chunk_sizes[0]}"
            )
        return [to_split]

    total_size = sum(chunk_sizes)
    if total_size == 0:
        raise ValueError("Total size of chunks must be greater than 0.")

    ratios = get_ratios_for_counts(chunk_sizes)
    counts = get_sampling_count_from_ratios(
        ratios={
            i: ratio for i, ratio in enumerate(ratios)
        },  # add dummy keys for the ratios
        sampling_size=to_split,
        force_non_zero=False,
    )
    counts = dict(sorted(counts.items()))  # reorder in the chunk order

    return list(counts.values())


def filter_batch_from_indices(
    batch: dict[str, Any],
    to_remove: set[int],
    index_key: str = "idx",
) -> dict[str, Any]:
    """Filter a batch dictionary to only include items at specified indices.

    Args:
        batch: A dictionary representing a batch of data (each key corresponds to stacked information).
        to_remove: A set of indices to filter out from the batch.
        index_key: The key in the batch dictionary that contains the indices.

    Returns:
        A filtered batch dictionary without the specified indices.

    Raises:
        ValueError: If an index is not a single integer.
    """
    keep_in_batch = [
        idx_position
        for idx_position, idx_value in enumerate(batch[index_key])
        if to_index(idx_value, index_key) not in to_remove
    ]
    if not keep_in_batch:
        return {}  # all samples already described

    def filter_batched_values(
        batched_value: list | torch.Tensor,
    ) -> list | torch.Tensor:
        """Inner function to remove already described samples from the batch."""
        filtered = [
            value
            for idx_value, value in enumerate(batched_value)
            if idx_value in keep_in_batch
        ]
        if isinstance(batched_value, torch.Tensor):
            return torch.stack(filtered, dim=0)
        else:
            return filtered

    return {
        key: filter_batched_values(batched_value)
        for key, batched_value in batch.items()
    }


def get_indices_with_labels(
    batch: dict[str, Any],
    label_key: str,
    exclude_labels: set[str],
    index_key: str = "idx",
) -> set[int]:
    """Get the set of index values for batch items whose sharing label values with exclude_labels.

    Args:
        batch: A dictionary representing a batch of data. It must contain the keys specified by label_key and index_key,
        where the values are lists or tensors of the same length. Label values can be strings or iterables of strings.
        label_key: The key in the batch dictionary that contains the labels.
        exclude_labels: A set of label strings to exclude.
        index_key: The key in the batch dictionary that contains the indices.

    Returns:
        A set of index values corresponding to items with excluded labels.

    Raises:
        ValueError: If the index of an item with an excluded label is not a single integer.
    """
    indices = set()
    for idx_value, label_value in zip(batch[index_key], batch[label_key]):
        labels = (
            {
                label_value,
            }
            if isinstance(label_value, str)
            else label_value
        )
        if exclude_labels.intersection(labels):
            indices.add(to_index(idx_value, index_key))

    return indices


def get_size_and_sampling_count_per_chunk(
    total_size: int, sampling_size: int, max_chunk_size: int
) -> tuple[list[int], list[int]]:
    """Get sizes and sampling sizes per chunk.

    Args:
        total_size: Total size of the data to sample from.
        sampling_size: Total number of samples to draw.
        max_chunk_size: Maximum size of each chunk.

    Returns:
        A tuple of two lists:
            - A list of integers representing the size of each chunk.
            - A list of integers representing the number of samples to draw from each chunk.

    Raises:
        ValueError: If sampling_size is greater than or equal to total_size.
    """
    if sampling_size >= total_size:
        raise ValueError("sampling_size must be less than or equal to total_size")

    if max_chunk_size >= total_size:
        return [total_size], [sampling_size]  # single chunk

    chunk_count = math.ceil(total_size / max_chunk_size)
    chunk_size = total_size // chunk_count
    chunk_sampling_size = sampling_size // chunk_count

    chunk_sizes = [chunk_size] * (chunk_count - 1)
    chunk_sizes.append(total_size - sum(chunk_sizes))
    chunk_sampling_sizes = [chunk_sampling_size] * (chunk_count - 1)
    chunk_sampling_sizes.append(sampling_size - sum(chunk_sampling_sizes))

    return chunk_sizes, chunk_sampling_sizes


def check_sampling_size(
    sampling_size: int | float, total_size: int | None = None, force_max: bool = False
) -> None:
    """Check the validity of the sampling size.

    Args:
        sampling_size: The sampling size to check (can be int or float).
        total_size: The total size of the data (Optional).
        force_max: Whether the sampling size is expected to be the maximum possible (1.0 for float, total for int)

    Raises:
        ValueError: If the sampling size is invalid based on its type and total size.
        If sampling_size is a float, it must be in the range (0.0, 1.0].
        If sampling_size is an int, it must be in the range (0, total_size].
    """
    if isinstance(sampling_size, float):
        if force_max:
            if not math.isclose(sampling_size, 1.0, rel_tol=1e-9, abs_tol=0.0):
                raise ValueError("Sampling size as float must be equal to 1.0")
        else:
            if not 0 < sampling_size <= 1.0:
                raise ValueError(
                    "Sampling size as float must be greater than 0.0 and at most 1.0"
                )

    if isinstance(sampling_size, int) and total_size is not None:
        if force_max:
            if sampling_size != total_size:
                raise ValueError(
                    "Sampling size as int must be equal to the total number of samples"
                )
        else:
            if not 0 < sampling_size <= total_size:
                raise ValueError(
                    "Sampling size as int must be greater than 0 and less or equal than the total number of samples"
                )


def check_all_same_type(iterable: Iterable[Any]) -> None:
    """Check if all elements in an iterable are of the same type.

    Args:
        iterable: An iterable containing elements to check.

    Raises:
        TypeError: If any element in the iterable is not of the expected type.
    """
    first_type = type(next(iter(iterable)))
    different = []
    for item in iterable:
        if not isinstance(item, first_type):
            different.append(type(item))

    if different:
        raise TypeError(
            f"All elements must be of the same type {first_type}. Found different types: {different}"
        )


def get_sampling_count_from_size(
    sampling_size: int | float, total_size: int | None = None
) -> int:
    """Get the sampling count from the sampling size.

    Args:
        sampling_size: The sampling size (can be int or float). If int, it represents the exact number of samples
        and it is required to be less than total_size. If float, it represents the fraction of total size, rounded
        down with a minimum of one sample, and it is required to be in the range (0.0, 1.0].
        total_size: The total size of the data (Optional, required if sampling_size is float).

    Returns:
        The calculated sampling count as an integer.

    Raises:
        ValueError: If the sampling size is invalid based on its type and total size.
    """
    if isinstance(sampling_size, int):
        if sampling_size <= 0:
            raise ValueError("Sampling size as int must be greater than 0.")

        if total_size is not None and not (sampling_size < total_size):
            raise ValueError(
                "Sampling size as int must be less than the total number of samples."
            )

        return sampling_size

    if not (0 < sampling_size <= 1.0):
        raise ValueError(
            "Sampling size as float must be greater than 0.0 and at most 1.0."
        )

    if total_size is None:
        raise ValueError("Total size must be provided when sampling size is a float.")

    return max(1, math.floor(sampling_size * total_size))


def transform_batch_from_multiple_to_binarized_targets(
    batch: dict[str, Any],
    target_key: str,
    label_key: str | None,
    target_to_label: dict[tuple[int, ...], str],
    merge_labels: bool = False,
    exclude_labels: set[str] | None = None,
    exclude_full_zero: bool = False,
) -> dict[str, Any]:
    """Transform a batch with multiple targets into a batch with binarized targets for each label.

    Args:
        batch: A dictionary representing a batch of data, where the target key contains a target with multiple
            values corresponding to the labels in target_to_label.
        target_key: The key in the batch dictionary that contains the target.
        label_key: The key in the batch dictionary that containes the labels.
        target_to_label: A mapping from unique target tuples to label values.
        merge_labels: Whether to merge the labels into a single label (default: False).
        exclude_labels: An optional set of labels to exclude from the transformation (default: None).
        exclude_full_zero: Whether to exclude the all-zero target from the transformation (default: False).

    Returns:
        A new batch dictionary where the target key contains binarized targets for each label
        and the label key contains the corresponding labels,
        with other batch elements duplicated accordingly.

    Raises:
        ValueError: If a unique target tuple is not found in `target_to_label`.
        ValueError: If no valid targets remain after applying the `exclude_full_zero` filter.
    """
    multi_target = batch[target_key]

    multi_target_shape = multi_target.shape
    bin_target_shape = list(multi_target_shape)
    bin_target_shape[1] = 1

    # create a new binarized target from the target
    # containing a different value for each label
    target_flattened = multi_target.movedim(1, -1).reshape(-1, multi_target_shape[1])
    target_per_label = {}
    for unique_target in get_unique_values_in_tensor(target_flattened, -1):
        if exclude_full_zero and (unique_target == 0).all():
            continue  # skip the all-zero target if specified

        unique_target_tuple = tuple(unique_target.tolist())
        if unique_target_tuple not in target_to_label:
            raise ValueError(
                f"Unique target {unique_target} not found in target_to_label mapping."
            )
        label = target_to_label[unique_target_tuple]

        if exclude_labels is not None and label in exclude_labels:
            continue

        new_target = (
            (target_flattened == unique_target.unsqueeze(0))
            .all(dim=1)
            .to(torch.uint8)
            .reshape(bin_target_shape)
        )

        target_per_label[label] = new_target

    if not target_per_label:
        raise ValueError(
            "No valid targets found after applying exclude_full_zero filter."
        )

    if merge_labels:
        new_label = "_".join(sorted(target_per_label.keys()))
        target_per_label = {
            new_label: torch.stack(list(target_per_label.values()), dim=0).sum(dim=0)
        }

    # duplicate the batch element for each label/target and
    # insert the corresponding binarized target/label in the batch alongside them.
    new_batch: dict[str, torch.Tensor | list[Any]] = {}
    n_values = len(target_per_label)

    for batch_key, batch_value in batch.items():
        if batch_key not in (target_key, label_key):
            if isinstance(batch_value, torch.Tensor):
                new_batch[batch_key] = torch.cat([batch_value] * n_values, dim=0)
            else:
                if not isinstance(batch_value, list):
                    raise ValueError(
                        f"Batch value for key {batch_key} must be a list or a torch.Tensor. Got {type(batch_value)}."
                    )
                new_batch[batch_key] = batch_value * n_values
        else:
            if batch_key == target_key:
                new_batch[target_key] = torch.cat(
                    [target for target in target_per_label.values()],
                    dim=0,
                )
            elif label_key is not None and batch_key == label_key:
                new_labels = []
                for label, target in target_per_label.items():
                    new_labels += [label] * len(target)
                new_batch[label_key] = new_labels

    # add label if not already there
    if label_key is not None and label_key not in new_batch:
        new_batch[label_key] = list(target_per_label.keys())

    return new_batch


def transform_batch_from_multilabel_to_independent_labels(
    batch: dict[str, torch.Tensor | list],
    label_key: str,
    merge_labels: bool = False,
    exclude_labels: set[str] | None = None,
) -> dict[str, torch.Tensor | list]:
    """Transform a batch with multilabel into a batch with one entry per label.

    Args:
        batch: A dictionary representing a batch of data, where the label key contains several labels.
        label_key: The key in the batch dictionary that contains the labels.
        merge_labels: Whether to merge the labels into a single label (default: False).
            If False, the batch will be duplicated for each label.
            If True, the labels will be merged into a single label by concatenating
            them with a separator (e.g., "_").
        exclude_labels: An optional set of labels to exclude from the transformation (default: None).

    Returns:
        A new batch dictionary where samples with multiple labels are split/merge in single entries.
    """
    # duplicate the batch element for each label and
    # insert the corresponding label in the batch alongside them.
    new_batch_as_lists = defaultdict(list)

    for sample_idx, labels in enumerate(batch[label_key]):
        if not isinstance(labels, tuple | set | list):
            labels = [
                labels,
            ]

        sample = {
            key: value[sample_idx] for key, value in batch.items() if key != label_key
        }

        not_excluded_labels = sorted(
            [
                label
                for label in labels
                if exclude_labels is None or label not in exclude_labels
            ]
        )
        if merge_labels and not_excluded_labels:
            not_excluded_labels = ["_".join(not_excluded_labels)]

        for label in not_excluded_labels:
            sample[label_key] = label
            for key, value in sample.items():
                new_batch_as_lists[key].append(value)

    # convert lists to tensors where applicable
    new_batch: dict[str, torch.Tensor | list] = {}
    for key, value in new_batch_as_lists.items():
        if isinstance(value[0], torch.Tensor):
            new_batch[key] = torch.stack(value, dim=0)
        else:
            new_batch[key] = value

    return new_batch


T = TypeVar("T")


def get_sampling_count_from_ratios(
    ratios: dict[T, float], sampling_size: int, force_non_zero: bool = False
) -> dict[T, int]:
    """Get the sampling count for each key from the ratios.

    Args:
        ratios: A dictionary mapping keys to their corresponding ratios (values between 0 and 1).
            the initial counts are computed by multiplying the sampling size by the ratios
            and taking the floor of the result. If the sum of the initial counts is less than
            the sampling size, the remaining samples are distributed one by one starting from the
            most represented key until the total count matches the sampling size.
        sampling_size: The total number of samples to draw.
        force_non_zero: Whether to force a non-zero sampling count for each key (default: False).
            If activated, the least represented keys will have at least 1 sample,
            and the most represented keys will have their count reduced accordingly to maintain the total sampling size.
    Returns:
        A dictionary mapping keys to their corresponding sampling counts (integers).
            The dictionary is sorted by count in ascending order.

    Raises:
        ValueError: If the ratios do not sum to 1.0.
        ValueError: If `force_non_zero` is True and the count for the highest-count key becomes zero
            while redistributing counts.
    """
    if not math.isclose(sum(ratios.values()), 1.0, rel_tol=1e-9, abs_tol=0.0):
        raise ValueError("Ratios must sum to 1.0")

    # compute the count per key and make sure they sum to the sampling size by
    # adjusting each count starting from the most represented key until the total count matches the sampling size
    counts = {key: math.floor(sampling_size * ratio) for key, ratio in ratios.items()}

    count_total = sum(counts.values())
    if count_total < sampling_size:
        counts = dict(sorted(counts.items(), key=lambda x: ratios[x[0]], reverse=True))
        to_distribute = sampling_size - count_total
        loop_count = math.ceil(to_distribute / len(counts))
        for _ in range(loop_count):
            for key in counts.keys():
                counts[key] += 1
                to_distribute -= 1
                if to_distribute == 0:
                    break

    assert sum(counts.values()) == sampling_size

    if not force_non_zero:
        return dict(sorted(counts.items(), key=lambda x: x[1]))

    # If force_non_zero is activated, adjust counts to ensure no key has a count of zero
    return force_non_zero_count(counts)


def force_non_zero_count(counts: dict[T, int]) -> dict[T, int]:
    # first, the zero counts are identified and incremented by 1,
    # while keeping track of how many were incremented
    added = 0
    for key, count in counts.items():
        if count == 0:
            added += 1
            counts[key] += 1

    # then, for each added count, the counts are sorted in descending order
    # and the highest count is decremented by 1 to maintain the total sampling size
    for _ in range(added):
        counts = dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))
        highest_count_key = next(iter(counts.keys()))
        counts[highest_count_key] -= 1
        if counts[highest_count_key] == 0:
            raise ValueError(
                f"While trying to adjust counts, the count for key '{highest_count_key}' became zero."
            )

    return dict(sorted(counts.items(), key=lambda x: x[1]))
