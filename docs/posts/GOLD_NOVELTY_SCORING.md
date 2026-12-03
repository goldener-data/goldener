# Find wrong labels with a reference you trust

![Twelve CIFAR-10 test images on a label sheet, each with the label it was given. Ten labels match the picture. Two are framed in gold because they are wrong: a dog labeled AIRPLANE and a dump truck labeled HORSE.](illustrations/novelty-label-sheet.jpg)

A labeling vendor sends back thousands of annotated images, and some labels are wrong: a dog tagged as an airplane, a dump truck tagged as a horse. In the training set, those labels teach the model noise. In the validation set, they distort the metrics you rely on. Reviewers can re-check only a small share of the batch. Random spot checks are the right way to estimate how many labels are wrong, but when errors are rare they spend most of the budget confirming correct ones.

`GoldNoveltyScorer` compares each new sample with trusted examples of the label it was given, then returns the sample IDs that look least like their label, highest score first. Nothing is trained. You need embeddings from a pretrained model and, for each label, some examples you already trust; the score is the distance to the nearest of them. On CIFAR-10, with 100 labels randomly swapped among 1,000 images, reviewing the 100 highest scores found 80 of them, where random checks would find about 10.

## Rank a batch of new labels for review

The example uses 2D vectors in place of image embeddings. Reviewed cats point one way and reviewed dogs the other. Each label gets its own tool, fitted on the vectors you trust for that label. The scorer compares every new sample with the reference of its own label, stores one score per vector in a local Pixeltable table, and returns the sample IDs to review. Fitting is separate from scoring, so the same fitted tools can check every later delivery.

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
    {"idx": 11, "vectorized": torch.tensor([0.95, 0.10]), "label": "cat"},
    {"idx": 12, "vectorized": torch.tensor([0.10, 0.95]), "label": "cat"},
    {"idx": 13, "vectorized": torch.tensor([0.15, 1.00]), "label": "dog"},
    {"idx": 14, "vectorized": torch.tensor([1.00, 0.05]), "label": "dog"},
    {"idx": 15, "vectorized": torch.tensor([0.05, 0.90]), "label": "dog"},
]
scorer = GoldNoveltyScorer(
    table_path=f"label_check_{uuid4().hex}",
    scorer=tools,
    label_key="label",
    batch_size=256,
)
table = scorer.score_in_table(new_batch)
to_review = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=2)

assert list(to_review) == [14, 12]
print({idx: round(score, 2) for idx, score in to_review.items()})  # {14: 0.73, 12: 0.68}
```

Samples 12 and 14 sit among the other label's examples, so the nearest trusted example of their own label is far away. They score 0.68 and 0.73, while the three correctly labeled samples score close to 0. The default distance is cosine: 0 means the same direction as a trusted vector, and 1 means orthogonal.

Use one tool per label for this job. A single tool fitted on every reviewed vector would score sample 12 at 0, because a dog labeled cat still has a dog right next to it in a shared reference. On the CIFAR-10 run below, a shared tool ranked the wrong labels no better than chance. The scorer also refuses to guess: if the batch contains a label without a tool, it raises `No scorer for labels {...}` before scoring anything.

## See the review queue on real images

To check the idea on real data, we embedded CIFAR-10 with DINOv2 ViT-S/14 through `GoldDescriptor`, using the 384-dimensional class token of images upscaled to 112 px. We used 250 training images per class as the trusted reference and 1,000 test images as the new batch. We replaced 100 of the test labels with a random other class, then scored each image against the reference of the label it carried.

![The 16 highest-scored images of the CIFAR-10 queue, each with its assigned label and what it shows, such as a dog labeled airplane and a bird labeled truck. All 16 labels are wrong. Below, the first eight correctly labeled images of the queue, at ranks 32 to 80, show unusual views such as a cropped cat, a tiny cat far away, and the tail light of a car.](figures/novelty-review-queue.png)

The first 31 images in the queue are all wrong labels, and so are 46 of the first 50. In random order, 50 reviews would find about 5. The first correct label appears at rank 32: a cropped cat seen from above. The correct labels that rank high are unusual views of their class, such as a tiny cat at the end of an alley or the tail light of a pink car. They are still worth a look, because unusual views are the edge cases that annotation guidelines need to cover. A high score means "unlike the trusted examples", not "wrong", and a low score does not certify a label either.

![Wrong labels found against images reviewed. Reviewing from the highest score follows the perfect-order line for the first 31 reviews, then finds 46 in 50 and 80 in 100, while random order is expected to find 10 in 100. All 100 wrong labels are found after 287 reviews.](figures/novelty-review-budget.png)

With 100 reviews, 10% of the batch, reviewers find 80 of the 100 wrong labels instead of 10. They find 90 after 150 reviews and all 100 after 287. Fitting the ten tools and scoring the 1,000 images took 1.6 seconds on CPU; computing the embeddings took most of the 82-second run.

Errors between look-alike classes are harder to catch. When the same 100 images got the look-alike label instead of a random one (cat and dog, automobile and truck, deer and horse, airplane and ship, bird and frog), the first 20 images still held 14 wrong labels and the first 100 held 43 of the 100, against 10 in random order.

## Build the reference you trust

The reference decides what "normal" means for each label, so build it from samples whose labels you have checked: an expert-reviewed subset, a gold set, or the audited data of a previous release. A wrong label inside the reference becomes normal for that label.

Describe the reference and the new batch with the same model, layer, preprocessing, and vectorizer, because the scorer only checks that vector widths match. Keep the new batch out of the reference too: a sample that is also in the reference scores 0. With Goldener, describe the reviewed samples and the delivery with the same `GoldDescriptor` settings and keep the label with `to_keep_schema`. Then fit one tool per label from the reviewed table and score the delivery table. In the block below, everything before `tools = {}` only builds two toy description tables.

```python
from uuid import uuid4

import numpy as np
import pixeltable as pxt
import torch

from goldener import (
    GoldDescriptor,
    GoldNearestNeighborNoveltyScoringTool,
    GoldNoveltyScorer,
    GoldTensorVectorizationTool,
    GoldTorchEmbeddingTool,
    GoldTorchEmbeddingToolConfig,
)

# Stand-in for a pretrained model: an image's embedding is its mean color.
embedder = GoldTorchEmbeddingTool(
    GoldTorchEmbeddingToolConfig(model=torch.nn.AdaptiveAvgPool2d(1))
)


def describe(name, samples):
    descriptor = GoldDescriptor(
        table_path=f"{name}_{uuid4().hex}",
        embedder=embedder,
        vectorizer=GoldTensorVectorizationTool(),
        to_keep_schema={"label": pxt.String},
    )
    return descriptor.describe_in_table(samples)


orange = torch.tensor([0.9, 0.4, 0.1])[:, None, None].expand(3, 8, 8)
blue = torch.tensor([0.1, 0.3, 0.8])[:, None, None].expand(3, 8, 8)
reviewed = describe("reviewed", [
    {"idx": 0, "data": orange, "label": "sunset"},
    {"idx": 1, "data": blue, "label": "sea"},
])
delivery = describe("delivery", [
    {"idx": 10, "data": orange, "label": "sunset"},
    {"idx": 11, "data": blue, "label": "sunset"},
    {"idx": 12, "data": blue, "label": "sea"},
])

tools = {}
for label in reviewed.select(reviewed.label).distinct().collect()["label"]:
    rows = reviewed.where(reviewed.label == label).select(reviewed.embeddings).collect()
    tools[label] = GoldNearestNeighborNoveltyScoringTool()
    tools[label].fit(torch.from_numpy(np.stack(rows["embeddings"])))

scorer = GoldNoveltyScorer(
    table_path=f"delivery_check_{uuid4().hex}",
    scorer=tools,
    label_key="label",
    vectorized_key="embeddings",
    batch_size=256,
)
table = scorer.score_in_table(delivery)
to_review = GoldNoveltyScorer.get_novelty_scores_per_idx(table, idx_key="idx", k=50)

assert list(to_review)[0] == 11
print({idx: round(score, 2) for idx, score in to_review.items()})
```

Sample 11, a blue image labeled sunset, comes first with a score of 0.66; the two correct labels match their reference exactly and score 0. `vectorized_key="embeddings"` points the scorer at the descriptor's default `description_key`. Labels are stored as strings, so convert integer class IDs to names before describing, for example with `dataset.classes[target]`. If you also pass a fitted `reducer`, the scorer applies it to the new vectors only, so fit the tools on `reducer.transform(reference)`. [Reducing the dimensionality of embeddings](GOLD_REDUCTION.md)

The search is exact and keeps each reference in memory as float32: 200,000 vectors of 384 dimensions take 293 MiB, and in our benchmark with 16 CPU threads, 1,000 new 384-dimensional vectors against 50,000 references took a quarter of a second.

## Triage new data without labels

The same scorer answers a second question: which samples of an unlabeled delivery, or of last week's production inputs, look least like anything you have seen? Fit one tool on the whole reference, such as the training set, pass it as `scorer=tool`, and leave out `label_key`.

To test this on CIFAR-10, we removed frogs and trucks from the reference and scored the same 1,000 test images without labels. Frogs and trucks make up 20% of the batch and 70% of the first 50 images in the queue.

![Novelty scores of 1,000 CIFAR-10 test images, one row per class. Frog and truck, which are missing from the reference, have the highest medians and supply 26 and 9 of the 50 highest-scored images. Cat and bird, which are in the reference, spread widely and also reach the top 50.](figures/novelty-unseen-classes.png)

New content rises, but a new class that resembles a known one rises less. The first seven images are frogs, while trucks stay closer to the reference: for 76 of the 100 trucks, the nearest reference image is an automobile. Birds and cats, seen classes with a lot of natural variety, also reach the top. Send the top of the queue to annotators first, or inspect it before trusting the model's confident predictions on those inputs. To spend an annotation budget on covering the whole pool rather than on its most unfamiliar samples, use embedding-based selection instead. [Choosing what to label with embedding-based selection](GOLD_SELECTION.md)

## Read the scores and keep the queue

The table stores one score per vector, keyed by `idx_vector` and linked to its sample `idx`. Retrieval returns vector scores by default, so pass `idx_key="idx"` to get one score per sample. A sample with several vectors, such as crops or patches, keeps its highest vector score, so one unusual crop is enough to flag the image. With `k`, you get the `k` highest scores sorted from the highest. Without it, the dictionary is not sorted.

Prefer `k` to an absolute `threshold`. Scores are raw distances whose scale depends on the model, the layer, and the label: on CIFAR-10, the median score of correct labels went from 0.31 for horse to 0.46 for cat. A single queue across labels is a good start. If one label fills the queue, pass `label_key` and `label_value` to `get_novelty_scores_per_idx` to build one queue per label.

The table is your review record. Calling the scorer again reuses completed scores, an interrupted run picks up where it stopped, and rows added to a source table later are the only ones scored on the next call. Two rules keep the record consistent. The fitted tools live in memory, so fit them again on the same reference before resuming. Stored scores are never recomputed, so write to a new `table_path` when the reference changes. For real batches, set `batch_size` as in the examples, because the default scores one vector at a time.

Try it on your next delivery: fit one tool per label on the samples your team has already reviewed, score the batch, and send the top 50 to review. If most of them are real errors, keep going down the queue. If most are correct but unusual, add them to the reviewed set and refit the tools before the next delivery. Once reviewers confirm a set of errors, grouping them can show a shared cause, such as an ambiguous guideline. [Using embedding clusters to investigate model errors](GOLD_CLUSTERIZER.md)

Density weighing answers a different question: how isolated a sample is within its own population, rather than how far it is from a separate reference. [Weighting training samples by embedding density](GOLD_DENSITY_WEIGHING.md) To plug in another scoring method, subclass `GoldNoveltyScoringTool` and implement `fitted`, `fit`, and `score`.
