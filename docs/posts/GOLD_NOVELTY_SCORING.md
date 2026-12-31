# Find wrong labels with a reference you trust

![The same 1,000 synthetic cat and dog labels drawn twice as small tags, light blue for correct labels and gold for the 100 swapped ones. On the left, as delivered, the gold tags are scattered across the whole sheet. On the right, in the review queue sorted by novelty score, 92 of them fill the first two rows, the first 100 reviews.](illustrations/novelty-label-queue.png)

Random spot checks tell you how many labels are wrong. They are a poor way to find them. If a labeling vendor returns 1,000 annotations and 100 are wrong, re-checking 100 random samples finds about 10 errors and confirms 90 correct labels. The other errors stay in the data, where they teach the model noise during training and distort your validation metrics.

`GoldNoveltyScorer` changes the order of the review, not its size. It compares each new sample with trusted examples of the label it was given and puts the samples least like their label first. Nothing is trained when using the default novelty scorer. You need embeddings from a pretrained model and, for each label, some examples you already trust; the score is the distance to the nearest of them. A high score means "unlike the trusted examples", not "wrong".



## Rank a delivery for review

The example uses 2D vectors in place of image embeddings: reviewed cats point one way and reviewed dogs the other, and the examples below stay with cats and dogs. Fit one tool per label on the vectors you trust. The scorer compares each new sample with the reference of its own label and stores the scores in a local Pixeltable table, then `get_novelty_scores_per_idx` returns the sample IDs to review, highest score first.

```python
from uuid import uuid4

import torch

from goldener import GoldNearestNeighborNoveltyScoringTool, GoldNoveltyScorer

trusted = {
    "cat": torch.tensor([[1.0, 0.1], [0.9, 0.2], [1.0, 0.0]]),
    "dog": torch.tensor([[0.1, 1.0], [0.2, 0.9], [0.0, 1.0]]),
}
tools = {}
for label, vectors in trusted.items():
    tools[label] = GoldNearestNeighborNoveltyScoringTool()
    tools[label].fit(vectors)

new_batch = [
    {"idx": 11, "idx_vector": 11, "vectorized": torch.tensor([0.95, 0.10]), "label": "cat"},
    {"idx": 12, "idx_vector": 12, "vectorized": torch.tensor([0.10, 0.95]), "label": "cat"},
    {"idx": 13, "idx_vector": 13, "vectorized": torch.tensor([0.15, 1.00]), "label": "dog"},
    {"idx": 14, "idx_vector": 14, "vectorized": torch.tensor([1.00, 0.05]), "label": "dog"},
    {"idx": 15, "idx_vector": 15, "vectorized": torch.tensor([0.05, 0.90]), "label": "dog"},
    {"idx": 16, "idx_vector": 16, "vectorized": torch.tensor([0.45, -0.90]), "label": "cat"},
    {"idx": 17, "idx_vector": 17, "vectorized": torch.tensor([0.90, 0.15]), "label": "cat"},
    {"idx": 18, "idx_vector": 18, "vectorized": torch.tensor([0.20, 1.00]), "label": "dog"},
]
scorer = GoldNoveltyScorer(
    table_path=f"label_check_{uuid4().hex}",
    scorer=tools,
    label_key="label",
    batch_size=256,
)
table = scorer.score_in_table(new_batch)
to_review = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=3)

assert list(to_review) == [14, 12, 16]
print({idx: round(score, 2) for idx, score in to_review.items()})  # {14: 0.73, 12: 0.68, 16: 0.55}
```

Samples 14 and 12 carry the other animal's label, so the nearest trusted example of their own label is far away: they score 0.73 and 0.68. Sample 16 comes third with 0.55, yet its label is right. It is a cat unlike any trusted cat, such as a cat seen from an unusual angle. A reviewer confirms the label, and adding sample 16 to the trusted cats widens what "cat" covers for the next delivery. The five other samples score close to 0. The default distance is 1 minus the cosine similarity: 0 means the same direction as a trusted vector, 1 means orthogonal, and 2 means the opposite direction.

 Fitting is separate from scoring. The default tool only stores a copy of the trusted vectors, so the same reviewed set can check every later delivery.

![Left, the trusted cat and dog vectors with the eight new samples. Sample 12, labeled cat, sits among the dogs, and sample 14, labeled dog, sits among the cats. Sample 16, a correctly labeled cat, points away from every trusted vector. A dashed curve links each of the three to the nearest trusted vector of its own label, at distances 0.68, 0.73 and 0.55. Right, the novelty scores: samples 14, 12 and 16 score 0.73, 0.68 and 0.55, and the other five score close to 0.](figures/novelty-per-label-vs-shared.png)

## Review the likely errors first

Eight samples make a readable example, not a test. To check the idea on a full delivery, the block below draws synthetic cat and dog embeddings from a fixed seed, so you can reproduce every number in this section. Each animal has three typical looks in a 32-dimensional space, and 5% of the photos are unusual views with more spread. Each label gets 200 trusted vectors, and the delivery holds 500 cats and 500 dogs, with 100 labels swapped at random.

```python
from uuid import uuid4

import torch

from goldener import GoldNearestNeighborNoveltyScoringTool, GoldNoveltyScorer

generator = torch.Generator().manual_seed(0)
dim, separation = 32, 0.8
animal = torch.randn(dim, generator=generator)
looks = {
    label: animal + separation * torch.randn(3, dim, generator=generator)
    for label in ("cat", "dog")
}


def photos(label, n):
    """Draw synthetic embeddings around three looks of a label; 5% are unusual views."""
    unusual = torch.rand(n, generator=generator) < 0.05
    look = looks[label][torch.randint(3, (n,), generator=generator)]
    noise = torch.where(unusual, 0.9, 0.5)[:, None]
    return look + noise * torch.randn(n, dim, generator=generator), unusual


references = {label: photos(label, 200)[0] for label in ("cat", "dog")}
tools = {}
for label, vectors in references.items():
    tools[label] = GoldNearestNeighborNoveltyScoringTool()
    tools[label].fit(vectors)

vectors = torch.cat([photos("cat", 500)[0], photos("dog", 500)[0]])
labels = ["cat"] * 500 + ["dog"] * 500
swapped = set(torch.randperm(1000, generator=generator)[:100].tolist())
delivery = [
    {"idx": idx, "idx_vector": idx, "vectorized": vector, "label": label}
    for idx, (vector, label) in enumerate(zip(vectors, labels))
]
for idx in swapped:
    delivery[idx]["label"] = "dog" if labels[idx] == "cat" else "cat"

scorer = GoldNoveltyScorer(
    table_path=f"cat_dog_delivery_{uuid4().hex}",
    scorer=tools,
    label_key="label",
    batch_size=256,
)
table = scorer.score_in_table(delivery)
queue = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=100)

is_swapped = [idx in swapped for idx in queue]
assert sum(is_swapped) == 92
print(sum(is_swapped), is_swapped.index(False) + 1)  # 92 50
```

The first 49 samples in the queue are all swapped labels, and 100 reviews find 92 of the 100, where random order finds about 10. All 100 are found after 123 reviews. With seeds 0 to 4, 100 reviews found 83 to 96.

![Swapped labels found against the number of samples reviewed, out of 100 swapped labels among 1,000 synthetic cat and dog samples. With separation=0.8, the first 49 reviews are all swapped labels and 100 reviews find 92. With separation=0.4, where cats and dogs look more alike, 100 reviews find 53. Random order finds 10 in 100 reviews.](figures/novelty-review-budget.png)

Errors between look-alike classes are harder to catch. With `separation=0.4`, cats and dogs look more alike, and 100 reviews find 53, five times random order. The scorer can only find errors that the embedding can tell apart.

Correct labels that reach the top are unusual: with `separation=0.8`, the 8 correct labels among the first 100 reviews are all unusual views, although unusual views are 5% of the delivery. On real data, those are the edge cases that annotation guidelines need to cover.

## Build the reference you trust

The reference defines "normal" for each label, so build it from samples whose labels you have checked, such as an expert-reviewed subset or the audited data of a previous release. A wrong label in the reference becomes normal for its label: with the cat and dog generator, swapping 10 of the 200 trusted labels of each animal cut the errors found in 100 reviews from 83-96 to 33-48 over seeds 0 to 4. To size it, note that the search is exact and holds each reference in memory as float32: 200,000 vectors of 384 dimensions take 293 MiB.

Describe the reference and the delivery with the same model, layer, preprocessing, and vectorizer, because the scorer only checks that vector widths match. Keep the delivery out of the reference, since a sample present in both scores 0. With Goldener, describe both with the same `GoldDescriptor` settings and keep the label with `to_keep_schema`. `fit_one_tool_per_label` below is a recipe to copy. The block continues the first example: each toy image is built from one of its cat or dog vectors, so the stand-in model gives that vector back.

```python
import numpy as np
import pixeltable as pxt

from goldener import (
    GoldDescriptor,
    GoldTensorVectorizationTool,
    GoldTorchEmbeddingTool,
    GoldTorchEmbeddingToolConfig,
)


def fit_one_tool_per_label(table, label_key="label", vectorized_key="embeddings"):
    tools = {}
    for label in table.select(table[label_key]).distinct().collect()[label_key]:
        rows = table.where(table[label_key] == label).select(table[vectorized_key])
        vectors = np.stack(rows.collect()[vectorized_key])
        tools[label] = GoldNearestNeighborNoveltyScoringTool()
        tools[label].fit(torch.from_numpy(vectors))
    return tools


def describe(name, samples):
    # Stand-in for your pretrained model: an image's embedding is its mean per channel.
    descriptor = GoldDescriptor(
        table_path=f"{name}_{uuid4().hex}",
        embedder=GoldTorchEmbeddingTool(
            GoldTorchEmbeddingToolConfig(model=torch.nn.AdaptiveAvgPool2d(1))
        ),
        vectorizer=GoldTensorVectorizationTool(),
        to_keep_schema={"label": pxt.String},
    )
    return descriptor.describe_in_table(samples)


def toy_image(vector):
    return vector[:, None, None].expand(-1, 8, 8)


reviewed_samples = [(label, v) for label, vectors in trusted.items() for v in vectors]
reviewed = describe("reviewed", [
    {"idx": i, "data": toy_image(vector), "label": label}
    for i, (label, vector) in enumerate(reviewed_samples)
])
delivery = describe("delivery", [
    {"idx": row["idx"], "data": toy_image(row["vectorized"]), "label": row["label"]}
    for row in new_batch
])

scorer = GoldNoveltyScorer(
    table_path=f"delivery_check_{uuid4().hex}",
    scorer=fit_one_tool_per_label(reviewed),
    label_key="label",
    vectorized_key="embeddings",
    batch_size=256,
)
table = scorer.score_in_table(delivery)
to_review = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=3)

assert list(to_review) == [14, 12, 16]
print({idx: round(score, 2) for idx, score in to_review.items()})  # {14: 0.73, 12: 0.68, 16: 0.55}
```

The queue is the same as in the first example: the two swapped labels, then the unusual cat. `vectorized_key="embeddings"` points the scorer at the descriptor's default output column. Labels must be strings that match the keys of the tool dict, so convert integer class IDs to names before describing.

## Triage new data without labels

The same scorer answers a second question: which inputs of an unlabeled delivery, or of last week's production traffic, look least like anything you have seen? Fit one tool on the whole reference, pass it as `scorer=tool`, and leave out `label_key`. Continuing the first example:

```python
everything_seen = GoldNearestNeighborNoveltyScoringTool()
everything_seen.fit(torch.cat(list(trusted.values())))

production = [
    {"idx": 21, "idx_vector": 21, "vectorized": torch.tensor([0.95, 0.15])},
    {"idx": 22, "idx_vector": 22, "vectorized": torch.tensor([-1.00, 0.20])},
]
triage = GoldNoveltyScorer(
    table_path=f"triage_{uuid4().hex}", scorer=everything_seen, batch_size=256
)
table = triage.score_in_table(production)
to_inspect = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=2)

assert list(to_inspect) == [22, 21]
print({idx: round(score, 2) for idx, score in to_inspect.items()})  # {22: 0.8, 21: 0.0}
```

Sample 22 points where no trusted cat or dog does and comes first, while sample 21 looks like a trusted cat. This shared reference could not see swapped labels, but without labels, "unlike anything seen" is the right question.

To check triage on a full batch, the next block continues the cat and dog block of the review section and adds an animal that the reference has never seen: a fox, drawn the same way as the cats and dogs. One tool fitted on all trusted cats and dogs scores an unlabeled batch of 450 cats, 450 dogs and 100 foxes.

```python
looks["fox"] = animal + separation * torch.randn(3, dim, generator=generator)
kinds = ["cat"] * 450 + ["dog"] * 450 + ["fox"] * 100
batch = torch.cat(
    [photos("cat", 450)[0], photos("dog", 450)[0], photos("fox", 100)[0]]
)

everything_seen = GoldNearestNeighborNoveltyScoringTool()
everything_seen.fit(torch.cat(list(references.values())))
triage = GoldNoveltyScorer(
    table_path=f"cat_dog_triage_{uuid4().hex}", scorer=everything_seen, batch_size=256
)
table = triage.score_in_table(
    [{"idx": idx, "idx_vector": idx, "vectorized": vector} for idx, vector in enumerate(batch)]
)
top = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=50)

foxes = sum(kinds[idx] == "fox" for idx in top)
assert foxes == 49
print(foxes)  # 49 foxes among the 50 highest scores
```

Foxes are 10% of the batch and 49 of the 50 highest scores. With seeds 0 to 4, they took 48 to 50.

A new animal that looks like a known one rises much less. Replace the first line with `looks["fox"] = looks["cat"] + 0.4 * torch.randn(3, dim, generator=generator)`, and foxes take only 12 of the 50 highest scores, 11 to 19 with seeds 0 to 4. Unusual views of cats and dogs take 31 of the places.

![Novelty scores of an unlabeled synthetic batch of 450 cats, 450 dogs and 100 foxes, scored against trusted cats and dogs, with one row each for typical cats, typical dogs, unusual cat and dog views, and foxes. Left, with foxes drawn as a new animal, foxes have the highest scores and take 49 of the 50 highest; unusual cat and dog views take 1. Right, with foxes drawn close to the cats, the 50 highest scores hold 12 foxes, 31 unusual cat and dog views and 7 dogs.](figures/novelty-unseen-classes.png)

When nothing in the batch is truly new, the top of the queue fills with unusual views of known animals, so treat the queue as a ranking to inspect, not as a drift test. To cover the whole pool rather than its most unfamiliar samples, use embedding-based selection instead. [Choosing what to label with embedding-based selection](GOLD_SELECTION.md)

## Keep the queue across deliveries

`get_novelty_scores_per_idx(table, idx_key="idx", k=50)` returns the 50 highest sample scores, highest first. Without `idx_key="idx"`, you get one score per vector, keyed by `idx_vector`. A sample with several vectors, such as crops with their own `idx_vector`, keeps its highest vector score, so one unusual crop flags the image. Prefer `k` to a fixed `threshold`, because scores are raw distances whose scale depends on the model, the layer, the label, and the data: in the review example, the median score of correct labels was 0.07 for cats and 0.09 for dogs, and in the triage example, the 50th highest score was 0.26 with new foxes and 0.14 with cat-like ones. If one label floods the queue, pass `label_key` and `label_value` to get one queue per label.

The table is your review record: calling the scorer again reuses completed scores, and an interrupted run resumes where it stopped. Three rules keep that record consistent:

- Refit the tools on the same reference before resuming, because they live in memory only.
- Give each delivery and each version of the reference its own stable `table_path`, such as `novelty_delivery_042_ref_v3`, and reuse that name to resume. Stored scores are never recomputed, and rows whose `idx_vector` is already in the table are skipped silently. A second delivery written to the same table would be skipped wherever its vector IDs repeat. The examples add a uuid suffix only so that you can run them repeatedly.
- Set `batch_size`. The default scores one vector at a time: in our test, 1,000 vectors took 48 s with the default and 1 s with `batch_size=256`.

## Try it on your next delivery

1. Describe the delivery with the same `GoldDescriptor` settings as your reviewed data.
2. Fit one tool per label on the reviewed samples, for example with `fit_one_tool_per_label`.
3. Score the delivery into a table named after this delivery and reference version.
4. Send the top 50 IDs (`idx_key="idx", k=50`) to review, and keep going while most of them are real errors.
5. Before the next delivery, add the samples your reviewers checked, with their corrected labels, to the trusted set and refit. Keep a small random audit to measure the error rate.

Once reviewers confirm a set of errors, clustering them can reveal a shared cause, such as an ambiguous guideline. [Using embedding clusters to investigate model errors](GOLD_CLUSTERIZER.md) To measure how isolated a sample is within its own population instead of its distance to a separate reference, use density weighing. [Weighting training samples by embedding density](GOLD_DENSITY_WEIGHING.md) To plug in another scoring method, subclass `GoldNoveltyScoringTool` and implement `fitted`, `fit`, and `score`.
