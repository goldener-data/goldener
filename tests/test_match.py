import pytest
import torch

from goldener import GoldMMDMatchingTool
from goldener.distance import DistanceType


@pytest.mark.parametrize(
    "argument,value",
    [
        ("n_permutations", 0),
        ("n_permutations", -1),
        ("n_permutations", 1.5),
        ("n_permutations", True),
        ("tolerance_factor", 0.0),
        ("tolerance_factor", -0.5),
        ("tolerance_factor", float("nan")),
        ("tolerance_factor", float("inf")),
        ("tolerance_factor", True),
    ],
)
def test_mmd_rejects_invalid_init_args(argument, value):
    with pytest.raises(ValueError, match=f"{argument} must be"):
        GoldMMDMatchingTool(**{argument: value})


@pytest.mark.parametrize(
    "distance,exponent", [(DistanceType.COSINE, 1.0), (DistanceType.EUCLIDEAN, 2.5)]
)
def test_mmd_permutation_test(distance, exponent):
    reference = torch.tensor([[1.0, 0.0]], dtype=torch.float64).repeat(12, 1)
    query = torch.tensor([[0.0, 2.0]]).repeat(10, 1)
    generator = torch.Generator().manual_seed(10)
    tool = GoldMMDMatchingTool(distance, generator=generator)
    with pytest.raises(ValueError, match="fit"):
        tool.detect(query)
    tool.fit(reference)
    with pytest.raises(ValueError, match="feature width"):
        tool.detect(torch.ones(2, 3))
    reference.zero_()
    state = tool.random_state
    assert torch.equal(state, generator.get_state())
    result = tool.detect(query)
    assert result["mmd2"] == pytest.approx(
        2 * (1 - torch.exp(torch.tensor(-exponent)).item())
    )
    assert result["p_value"] == 0.01
    assert not torch.equal(state, generator.get_state())
    tool.update_random_state(state)
    assert torch.equal(state, generator.get_state())
    assert tool.detect(query) == result
    tool.fit(query[:1])
    assert tool.detect(query) == pytest.approx({"mmd2": 0.0, "p_value": 1.0})


@pytest.mark.parametrize(
    "x",
    [
        torch.ones(2),
        torch.empty(0, 2),
        torch.ones(1, 2, dtype=torch.long),
        torch.tensor([[float("nan"), 0.0]]),
    ],
)
def test_invalid_vectors(x):
    tool = GoldMMDMatchingTool()
    with pytest.raises(ValueError, match="x"):
        tool.fit(x)
    assert not tool.fitted
