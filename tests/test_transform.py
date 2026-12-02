import pytest
import torch
from torch.utils.data import Dataset

from goldener.embed import GoldTorchEmbeddingTool, GoldTorchEmbeddingToolConfig
from goldener.novelty import GoldNearestNeighborNoveltyScoringTool
from goldener.transform import GoldAugmentedDataset


class ImageDataset(Dataset):
    def __init__(self, n=6):
        generator = torch.Generator().manual_seed(0)
        self.data = torch.rand(n, 3, 4, 4, generator=generator) + 1.0

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {"data": self.data[idx], "target": torch.tensor(idx)}


class DummyEmbedder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 5, 1)

    def forward(self, x):
        return self.conv(x)


def make_embedder():
    return GoldTorchEmbeddingTool(
        GoldTorchEmbeddingToolConfig(model=DummyEmbedder(), layers=["conv"])
    )


def keep(sample):
    return sample


def flip_channels(sample):
    return {**sample, "data": sample["data"].flip(0)}


def destroy(sample):
    return {**sample, "data": -sample["data"]}


class TestGoldAugmentedDataset:
    def test_fits_unfitted_scorer_on_non_augmented_samples(self):
        scorer = GoldNearestNeighborNoveltyScoringTool()
        dataset = GoldAugmentedDataset(
            ImageDataset(), make_embedder(), scorer, transform=keep
        )

        assert scorer.fitted
        assert len(dataset) == 6
        assert scorer._reference_bank.shape == (6 * 16, 5)

    def test_keeps_fitted_scorer(self):
        scorer = GoldNearestNeighborNoveltyScoringTool()
        scorer.fit(torch.rand(4, 5))
        bank = scorer._reference_bank

        GoldAugmentedDataset(ImageDataset(), make_embedder(), scorer, transform=keep)

        assert scorer._reference_bank is bank

    @pytest.mark.parametrize(
        "transform, threshold, accepted",
        [
            pytest.param(keep, 0.5, True, id="unchanged-sample-accepted"),
            pytest.param(flip_channels, 2.0, True, id="loose-threshold-accepted"),
            pytest.param(destroy, 0.0, False, id="strict-threshold-falls-back"),
        ],
    )
    def test_accepts_or_falls_back(self, transform, threshold, accepted):
        base = ImageDataset()
        dataset = GoldAugmentedDataset(
            base,
            make_embedder(),
            GoldNearestNeighborNoveltyScoringTool(),
            transform=transform,
            threshold=threshold,
        )

        item = dataset[2]

        expected = transform(base[2]) if accepted else base[2]
        assert torch.equal(item["data"], expected["data"])
        assert item["target"] == 2

    def test_retries_until_acceptable_sample(self):
        calls = []

        def flaky(sample):
            calls.append(1)
            return sample if len(calls) == 3 else destroy(sample)

        base = ImageDataset()
        dataset = GoldAugmentedDataset(
            base,
            make_embedder(),
            GoldNearestNeighborNoveltyScoringTool(),
            transform=flaky,
            threshold=0.0,
            trials=3,
        )

        item = dataset[0]

        assert len(calls) == 3
        assert torch.equal(item["data"], base[0]["data"])

    def test_uses_transform_no_augmentation_as_fallback(self):
        base = ImageDataset()
        dataset = GoldAugmentedDataset(
            base,
            make_embedder(),
            GoldNearestNeighborNoveltyScoringTool(),
            transform=destroy,
            transform_no_augmentation=flip_channels,
            threshold=0.0,
            trials=2,
        )

        assert torch.equal(dataset[1]["data"], base[1]["data"].flip(0))

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            pytest.param({"trials": 0}, "trials", id="zero-trials"),
            pytest.param({"threshold": float("nan")}, "threshold", id="nan-threshold"),
        ],
    )
    def test_rejects_invalid_arguments(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            GoldAugmentedDataset(
                ImageDataset(),
                make_embedder(),
                GoldNearestNeighborNoveltyScoringTool(),
                transform=keep,
                **kwargs,
            )

    def test_rejects_empty_dataset_for_unfitted_scorer(self):
        with pytest.raises(ValueError, match="empty"):
            GoldAugmentedDataset(
                ImageDataset(0),
                make_embedder(),
                GoldNearestNeighborNoveltyScoringTool(),
                transform=keep,
            )
