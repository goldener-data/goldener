# Which 3D scans does your model keep getting wrong?

![Point clouds of boxes 12, 13 and 22 with their reference and predicted volumes. The prediction for cube 13 overshoots by 4 litres and the one for shallow box 22 by 2.4 litres.](illustrations/prediction-analysis-scans.png)

Imagine you're evaluating a model that estimates box volume from 3D scans. Across ten synthetic scans, its mean absolute error is 1.12 litres.

The biggest miss is scan 13. The box holds 8 litres and the model predicts 12. If you're looking for a mistake that keeps happening, start with scan 22. Every shallow box in this example has an error of at least 1.8 litres.

`GoldPredictionAnalyzer` helps you find those patterns in a validation set. Give it embeddings, cluster assignments and a loss for each vector. It ranks groups by mean loss and gives you the individual scores and IDs to check whether one bad prediction accounts for most of the error.

## Group the scans by shape

Save the three Python blocks in order as `review_scans.py` in the repository root and run `uv run python review_scans.py`. We'll supply synthetic predictions so you can try the analysis without training a model.

Each scan is a set of points spaced 2 cm apart on the surface of a box. All boxes are 20 cm deep. We'll use the width and height measured from the points as a two-dimensional embedding. K-means sees only those dimensions when it groups the scans.

```python
from uuid import uuid4

import torch
from sklearn.cluster import KMeans

from goldener import (
    GoldHardPredictionAnalysisTool,
    GoldPredictionAnalyzer,
    GoldSKLearnClusteringTool,
)

# Scan ID, width (cm), height (cm), predicted volume (litres)
scans = [
    (11, 18, 18, 6.36),
    (12, 18, 22, 8.00),
    (13, 20, 20, 12.00),
    (14, 20, 24, 9.40),
    (15, 22, 18, 8.00),
    (16, 22, 22, 9.90),
    (17, 24, 20, 9.40),
    (21, 30, 6, 5.40),
    (22, 32, 8, 7.52),
    (23, 34, 6, 6.18),
]
depth = 20


def scan_box(width, height):
    axes = [torch.arange(0, size + 1, 2) for size in (width, depth, height)]
    points = torch.cartesian_prod(*axes)
    surface = (points == 0) | (points == points.amax(dim=0))
    return points[surface.any(dim=1)].float()


clouds = [scan_box(w, h) for _, w, h, _ in scans]
extents = torch.stack([p.amax(dim=0) - p.amin(dim=0) for p in clouds])
vectors = extents[:, [0, 2]]
clusterer = GoldSKLearnClusteringTool(KMeans(random_state=0, n_init=10))
clusters = clusterer.fit(vectors, n_clusters=2)
```

## Compare the errors across groups

Subtract each box's reference volume from the prediction. Keep the sign for review and use the absolute error as the loss so overestimates and underestimates can't cancel out. In its default loss mode, `GoldHardPredictionAnalysisTool` uses the loss directly as the severity. The scores stay in litres.

```python
rows = []
signed_errors = {}
for i, (scan_id, width, height, predicted) in enumerate(scans):
    reference = width * depth * height / 1000
    signed_errors[scan_id] = predicted - reference
    rows.append(
        {
            "idx": scan_id,
            "idx_vector": i,
            "vectorized": vectors[i],
            "cluster": int(clusters[i]),
            "loss": abs(signed_errors[scan_id]),
        }
    )

analyzer = GoldPredictionAnalyzer(
    table_path=f"scan_review_{uuid4().hex}",
    analyzer=GoldHardPredictionAnalysisTool(),
    prediction_key="loss",
    batch_size=10,
)
table = analyzer.analyze_in_table(rows)
groups = analyzer.get_prediction_analyses(table)
for group in groups:
    analysis = group["analysis"]
    print(sorted(group["sample_indices"].tolist()), f"{analysis.score:.2f} L")
# [21, 22, 23] 2.10 L
# [11, 12, 13, 14, 15, 16, 17] 0.70 L
```

![Width and height embeddings for all ten scans. The three wide, shallow boxes average 2.10 litres of absolute error. The other seven average 0.70 litres despite the 4-litre error on scan 13.](figures/prediction-analysis-embeddings.png)

The three shallow boxes have **three times the mean error** of the other seven. The analyzer returns the highest mean first by default. Each vector counts once, so a scan with several vectors would contribute several times.

## Open the scans behind the mean

The group summaries are ranked, but the members still need sorting. Pair each score with its sample and vector IDs first so you can trace it back to the original scan.

```python
first = groups[0]
members = zip(
    first["analysis"].vector_scores.tolist(),
    first["sample_indices"].tolist(),
    first["vector_indices"].tolist(),
)
for error, scan_id, vector_id in sorted(members, reverse=True):
    difference = signed_errors[scan_id]
    print(
        f"Scan {scan_id}, vector {vector_id}, "
        f"loss {error:.2f} L, error {difference:+.2f} L"
    )
# Scan 22, vector 8, loss 2.40 L, error +2.40 L
# Scan 23, vector 9, loss 2.10 L, error +2.10 L
# Scan 21, vector 7, loss 1.80 L, error +1.80 L
```

Open scan 22, then compare it with 23 and 21. All three errors are positive. The model overestimates the volume of every shallow box in this set.

Now replace `first = groups[0]` with `first = analyzer.get_prediction_analyses(table, sort_by="variance")[0]` and rerun the last block. The taller boxes come first because their errors vary the most in magnitude. Scan 13 misses by 4 litres. Its six neighbors each miss by at most 0.22 litres, in both directions.

## Try it on your validation set

Pass a [clustered Pixeltable table](GOLD_CLUSTERIZER.md) with embeddings, losses, cluster assignments, a stable sample `idx` and a unique `idx_vector` per row to `analyze_in_table`. Independent clustering fits can reuse cluster IDs. If you cluster by label, run one fit per label and pass the same `label_key` to the analyzer to keep those groups separate.

The example creates a fresh result table each run. To resume, reuse the same table path with unchanged inputs and settings. Use a new path for a new checkpoint.

For classification, use `GoldHardPredictionAnalysisTool(mode="probability")`. Set `prediction_key` to the name of the class probability column and `target_key` to the name of the matching integer one-hot or multi-hot target column. When both target and non-target classes are present, the default score is `(1 - min_target_probability + max_non_target_probability) / 2`. A prediction of `[0.1, 0.9]` against `[1, 0]` scores 0.9. Omit `target_key` and the score measures uncertainty, `1 - max(p)`. The same prediction scores just 0.1 because the model was confidently wrong.

Before changing your training data, check whether the pattern holds on fresh scans. Use `clusterer.predict` with the fitted clusterer to keep the groups comparable. In this example the shallow boxes are also the widest. Try wide, tall boxes and narrow, shallow ones to help separate the two effects.
