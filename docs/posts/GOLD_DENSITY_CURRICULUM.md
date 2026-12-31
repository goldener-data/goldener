# Start training on typical routes, then bring in the detours

![Eight synthetic bicycle routes share the same start and finish. Six stay close to the main corridor, while R02 swings north and R05 swings south.](illustrations/curriculum-bike-routes.png)

A bike-route ETA model might see many trips along one corridor and only a few that swing north or south. With ordinary shuffling, a big detour can land in the first batch. What if you want the first few updates to focus on the route shapes riders take most often?

`GoldDensityWeightsCurriculumBatchSampler` uses embedding neighborhoods to make that choice. It starts with samples whose embeddings have close neighbors, then expands the training pool toward sparser neighborhoods on a schedule you set. Once the pool reaches the full dataset, it stays there.

## Give the routes a simple embedding

Save the two Python blocks in order as `bike_curriculum.py` in the repository root and run `uv run python bike_curriculum.py`.

Each synthetic route has nine waypoints with local east and north coordinates in kilometers. All eight start and end on the same east–west line. The toy encoder measures how far each route strays north and how far it strays south. Those two distances are the embedding coordinates plotted below. The route IDs make it easy to read the batches.

```python
from uuid import uuid4

import torch
from torch.utils.data import DataLoader

from goldener import (
    GoldDensityWeigher,
    GoldDensityWeightsCurriculumBatchSampler,
    GoldDescriptor,
    GoldKnnDensityWeighingTool,
    GoldTensorVectorizationTool,
    GoldTorchEmbeddingTool,
    GoldTorchEmbeddingToolConfig,
    PacingFunction,
)

east = torch.linspace(0, 4, 9)
bend = torch.tensor([0.0, 0.5, 1.0, 0.5, 0.0, -0.5, -1.0, -0.5, 0.0])


def make_track(northward, southward):
    north = northward * bend.clamp_min(0) + southward * bend.clamp_max(0)
    return torch.stack((east, north))


route_shapes = [
    ("R01", 0.20, 0.12),
    ("R02", 1.30, 0.16),
    ("R03", 0.26, 0.22),
    ("R04", 0.36, 0.16),
    ("R05", 0.24, 1.20),
    ("R06", 0.32, 0.26),
    ("R07", 0.48, 0.25),
    ("R08", 0.22, 0.38),
]
training_data = [
    {"idx": pos, "route": route, "data": make_track(northward, southward)}
    for pos, (route, northward, southward) in enumerate(route_shapes)
]


class RouteEmbedding(torch.nn.Module):
    def forward(self, tracks):
        north = tracks[:, 1, :]
        excursions = torch.stack((north.amax(dim=1), -north.amin(dim=1)), dim=1)
        return excursions.unsqueeze(-1)
```

The encoder returns shape `(batch, 2, 1)`, and `GoldTensorVectorizationTool` produces one two-dimensional vector per route. Here the density score is the mean Euclidean distance to the two nearest other routes in that space. Smaller scores come first, so routes in the tight corridor group enter before either detour.

## Watch the training pool grow

Start with half the routes and expand the pool linearly through epoch 4. Epoch numbering starts at zero. Pass the sampler as `batch_sampler` so the `DataLoader` can fetch the original routes in each batch.

```python
run_id = uuid4().hex
descriptor = GoldDescriptor(
    table_path=f"bike_embeddings_{run_id}",
    embedder=GoldTorchEmbeddingTool(
        GoldTorchEmbeddingToolConfig(model=RouteEmbedding())
    ),
    vectorizer=GoldTensorVectorizationTool(),
)
weigher = GoldDensityWeigher(
    table_path=f"bike_density_{run_id}",
    weigher=GoldKnnDensityWeighingTool(k=2, power=1.0),
    vectorized_key=descriptor.result_key,
    exclude_same_sample=True,
)
sampler = GoldDensityWeightsCurriculumBatchSampler(
    dataset=training_data,
    batch_size=2,
    descriptor=descriptor,
    weigher=weigher,
    pacing=PacingFunction.LINEAR,
    start_ratio=0.5,
    full_data_epoch=4,
    shuffle=False,
)
loader = DataLoader(training_data, batch_sampler=sampler)

for epoch in (0, 2, 4):
    print(sampler.get_info_for_epoch(epoch))
    sampler.set_epoch(epoch)
    print([batch["route"] for batch in loader])
```

For a PyTorch `Subset`, both batch samplers pass the original samples to the descriptor’s `collate_fn`. Return a dictionary in sample order without `idx`. The sampler adds a local position for each occurrence, including repeated entries.

![Three panels show the same eight route embeddings. At epoch 0, four points in the dense neighborhood are admitted. At epoch 2, six nearby points are admitted. At epoch 4, both distant points are also admitted.](figures/bike-density-curriculum.png)

| Epoch | Routes admitted | Batches | Detours admitted |
| ---: | ---: | ---: | --- |
| 0 | 4 of 8 | 2 | None |
| 2 | 6 of 8 | 3 | None |
| 4 | 8 of 8 | 4 | R02 and R05 |

R05 first appears in epoch 3, when seven routes are eligible. R02 joins in epoch 4. An epoch draws each admitted route once with the default `drop_last=False`. The example uses `shuffle=False` to expose the ranking. In training, the default `shuffle=True` shuffles the admitted routes before forming batches.

The sampler advances automatically when iteration begins, so the example calls `set_epoch` to jump to the three epochs shown. `get_info_for_epoch` previews sample and batch counts without advancing the sampler. With observed ride times attached to the dataset, the same loader can feed an ETA training loop.

## Try a curriculum on your own training set

Use a descriptor with an encoder whose notion of similarity fits your task. The sampler computes its ranking once at construction. With multiple vectors per sample, it ranks by their mean raw score. Give the sampler and loader the same indexable training dataset. Use dataset positions for `idx` and keep external ride IDs in their own field. Reuse Pixeltable results only with the same ordered data and scoring setup.

Start with `LINEAR`, set `start_ratio` to give your early epochs enough examples and `full_data_epoch` to leave time to train on the full set. `ROOT` expands the pool faster early on, `EXPONENTIAL` expands it more slowly, and `STEP` holds the starting pool until the full-data epoch. Check batch counts before configuring a learning-rate schedule that steps per batch. With `drop_last=True`, a pool smaller than the batch size yields no batches.

Inspect batches at epoch 0 and `full_data_epoch` before training. Check whether the first pool covers the cases your model needs to see early. Density reflects typicality in the chosen embedding. Here that means route shape, while ETA difficulty can also depend on grade and traffic. Try the sampler in your training loop and compare with your usual shuffling at a comparable optimizer-step budget. For route ETA, track error on both common routes and detours in held-out data. [How Goldener scores embedding density](GOLD_DENSITY_WEIGHING.md)
