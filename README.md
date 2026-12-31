<picture class="github-only">
    <img
        alt="Goldener Logo"
        src="https://raw.githubusercontent.com/goldener-data/goldener/main/docs/statics/goldener_brand.png"
        width="70%"
    />
</picture>

A Python library for data-centric orchestration during the full lifecycle of Artificial Intelligence pipelines.

[![License](https://img.shields.io/badge/License-Apache%202.0-0530AD.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI Package](https://img.shields.io/pypi/v/goldener?color=6D165C)](https://pypi.org/project/goldener/)

[**Overview**](#overview) |
[**Principles**](#key-design-principles) |
[**Features**](#example-of-features) |
[**Installation**](#installation) |
[**Contribute**](#contribute) |
[**Contributors**](#contributors)

# Overview

Goldener is an **open-source Python library** (Apache 2 licence) designed to manage the **orchestration
of data** during the full lifecycle of Artificial Intelligence (AI) pipelines.

In the AI era, the data is the new gold. Being able to collect it is already something
but **creating value from it is the real challenge**. Goldener is designed to help make the most of the available data.
It provides tools to orchestrate data during the full lifecycle of Artificial Intelligence pipelines,
from the training phase to the monitoring phase.

All Goldener's features are built from the same core principle: the semantics of data can be described
by embeddings extracted from pre-trained/foundational models. This semantic representation is general enough
to emphasize the differences or similarities between the data samples.

Goldener applies data-centric processes/algorithms on these representations to make the **right data**
available at the **right time**, allowing to **optimize the performance** of any AI pipelines
while **minimizing the costs** (time, performance, computing resources).

When it's time to annotate data, Goldener finds the most representative subset to annotate. During annotation, it can help
to define annotation guidelines by spotting specific cases or as well run annotation quality checks.
Once enough data is annotated, Goldener can split it in multiple sets (train, validation, test) ensuring the reproduction
of the task variability. During the training phase, Goldener can efficiently balance the data
to optimize the training time and the model performance. Finally, when the model is deployed, Goldener can find
the most informative data to monitor the model performance and detect any drift in the data distribution.

As illustrated in the [Goldener's open research](https://github.com/goldener-data/goldener-research) repository,
the possibilities are endless. Every step of the AI lifecycle includes inefficiencies that can be solved
by data-centric processes based on pre-trained/foundational embeddings. Goldener aims to gather all
the possible solutions in one place, universal for all data and task types.

# Key design principles

Artificial intelligence is deployed everywhere, and the data it processes can have multiple shapes. To deal
with the diversity of data and tasks, Goldener is designed to be:

- **Modality-agnostic**: All the features are actionable for any data modalities (text, image, video, tabular, etc.)
and even for multimodality data.
- **Customizable**: All features leverage specifiable tools. These tools are defined following standard API patterns
allowing anyone to implement their own tools to customize the behavior of the features.
- **Standard dependencies**: Goldener is built on standard dependencies (PyTorch, numpy, scikit-learn, etc.) to ensure
compatibility with the most common AI pipelines while limiting the need for new dependencies.

The AI lifecycle is often iterative and incremental. The success of an AI pipeline is a trade-off between the speed
to release it for a real-life confrontation and its performance. At the same time, the computing resources
are often scarce (distributed across different locations, restricted throughput and memory) and the datasets often large
and continuously growing. In order to keep the lifecycle fast enough and be adaptable to any computing resources,
Goldener is articulated around the following principles:

- **Progressive batch processing**: Each task can be stopped and restarted on demand (or failure).
Already computed results are not recomputed.
- **Multipurposes embeddings**: The same embeddings are used for different tasks (selection, splitting, monitoring, etc.).
They are computed once and stored for later use. This allows to save time and computing resources.
- **Distributed first**: Any task can be distributed across multiple machines.
- **On demand access to pipelines**: All processing pipelines are serializable.
They are stored and available whenever a new request is made.

# Example of features

Supply a stable, nonnegative integer `idx` for every sample. Each precomputed vector must be a finite floating-point array of shape `(D,)`, giving batches of shape `(B, D)`. When you pass precomputed vectors, also supply a unique `idx_vector` for each vector. Vectors from the same sample share its `idx`. A custom collate function must preserve these IDs. When Goldener creates vectors, it assigns their `idx_vector` values. Use `result_key` to name a stage's output column. When a stage processes precomputed vectors from a table, set `include_tensors_in_table=True` to copy its input tensors into the result table. Dataset inputs always retain those tensors.

To resume a computation, reuse the same inputs, settings, and table path. Goldener skips complete samples and fills missing results under their original IDs.

If `restrict_to` matches no rows during staging, `stage_source` preserves existing rows or returns an empty table on a first run. `GoldSelector.select_in_table` applies `restrict_to` after staging and raises `ValueError` if no samples match.

## Sampling among not annotated data

Goldener can find the most representative data subset to annotate. It can extract and store semantic knowledge of the data
from embeddings extracted with pre-trained models. Then, it leverages this knowledge to find the most representative
subset of data to annotate. This subset of data can be annotated in order to train or monitor a model.

```python
from goldener import (
    GoldSelector,
    GoldDescriptor,
    GoldTorchEmbeddingTool,
    GoldTorchEmbeddingToolConfig,
    GoldTensorVectorizationTool,
)

# my_model, my_layers, and dataset are user-supplied.
gd = GoldDescriptor(
    table_path="my_table_for_description",
    embedder=GoldTorchEmbeddingTool(
        GoldTorchEmbeddingToolConfig(
            model=my_model,
            layers=my_layers,
        )
    ),
    vectorizer=GoldTensorVectorizationTool(),
)

# Descriptor stores vectors under result_key (default "embeddings").
gs = GoldSelector(
    table_path="my_table_for_selection",
    vectorized_key=gd.result_key,
)

description = gd.describe_in_table(dataset)
selection_table = gs.select_in_table(description, 100, "to_annotate")
selected = GoldSelector.get_selection_indices(
    selection_table,
    value="to_annotate",
)

```

By default, `GoldSelector` uses `GoldGreedyKernelPointsSelectionTool`, which relies on Coreax. Coreax is not
installed on Windows, so on Windows replace the `GoldSelector` above with one that uses another selection tool:

```python
from goldener import GoldGreedyKCenterSelectionTool

gs = GoldSelector(
    table_path="my_table_for_selection",
    vectorized_key=gd.result_key,
    selection_tool=GoldGreedyKCenterSelectionTool(device="cpu"),
)
```

## Scoring novel vectors against a reference

New data does not always resemble the data already known by a model or a team. Some samples show situations that
were never seen before, some come from a shifted distribution, and some are simply mislabeled. Finding them by hand
in a large batch of new data is slow and error prone.

Goldener can score how novel each new sample is compared to a reference set, such as the training set, previously
reviewed data, or data known to be correctly annotated. The higher the score, the less the sample resembles the
reference. These scores can be used to prioritize annotation or review, to detect out-of-distribution data or drift
in production, or to check annotations by comparing the samples of each label to a reference of the same label.

`GoldNoveltyScorer` compares the new and reference samples using their embeddings. Scores are stored per vector;
when a sample has multiple vectors, retrieving scores by sample `idx` keeps its highest vector score by default.

```python
from goldener import GoldNearestNeighborNoveltyScoringTool, GoldNoveltyScorer

# reference_vectors is a 2D tensor and new_vectors is a PixelTable table,
# both produced with the same embedding model and vectorization settings.
tool = GoldNearestNeighborNoveltyScoringTool()
tool.fit(reference_vectors)
scorer = GoldNoveltyScorer(table_path="my_table_for_novelty", scorer=tool)
score_table = scorer.score_in_table(new_vectors)

# Up to 50 samples, from the most novel to the least novel.
most_novel = GoldNoveltyScorer.get_novelty_scores_per_idx(
    score_table, idx_key="idx", k=50
)
```

See [Find wrong labels with a reference you trust](docs/posts/GOLD_NOVELTY_SCORING.md) for a runnable label check, results on synthetic embeddings, and triage of unlabeled data.

## Check for distribution shift

A production batch can look different from the training population even when individual samples look familiar.
Use a `GoldDatasetMatchingTool` to compare whole populations, for example to detect drift between the training set and
new data, or to check how closely a split or a selection resembles a reference.
Produce both populations with the same embedding model and vectorization settings, as 2D tensors with one vector
per row.

```python
import torch

from goldener import GoldMMDMatchingTool

tool = GoldMMDMatchingTool(generator=torch.Generator().manual_seed(42))
tool.fit(training_vectors)
result = tool.match(production_vectors)
print(result)  # {"mmd2": ..., "p_value": ...}
```

With GoldMMDMatchingTool, the test returns the squared maximum mean discrepancy (`mmd2`) between the two populations and a permutation
`p_value`. Larger discrepancies and small p-values warrant investigation. They cannot establish that accuracy fell,
and a large p-value cannot prove that the populations are equivalent. The default 99 permutations give a minimum
p-value of 0.01. The kernel needs quadratic memory in the total number of vectors, so subsample large populations before matching.

Try [Spot a change in what customers buy together](docs/posts/GOLD_DATASET_MATCHING.md) to see how two batches of café orders
can have identical item totals and very different drink and pastry pairings.

## Splitting annotated data in train and validation sets

Goldener can split data between the train and validation sets ensuring that the training set is containing
most of the different situations for the tasks. From a description of the samples (embeddings), the most different/unique
elements are kept for the training set while the least informative ones are kept for the validation set.

```python
from goldener import (
    GoldSet,
    GoldSplitter,
    GoldDescriptor,
    GoldSelector,
)

# Reuse the descriptor from smart sampling (vectorizer included).
# dataset is user-supplied. The selector must read the descriptor output column.
gd = GoldDescriptor(...)
gselector = GoldSelector(
    table_path="my_table_for_selection",
    vectorized_key=gd.result_key,
)
gs = GoldSplitter(
    sets=[GoldSet("train", 0.7), GoldSet("val", 0.3)],
    descriptor=gd,
    selector=gselector,
)

split_table = gs.split_in_table(dataset)
splits = GoldSplitter.get_split_indices(
    split_table, selection_key="selected", idx_key="idx"
)
train_indices = splits["train"]
val_indices = splits["val"]

```

## Clustering data to define annotation guidelines

Among the data, there are often multiple "modes" (e.g. different types of images, different types of text, etc.).
Goldener can clusterize the data to find these different modes. Then, the different clusters can be leveraged
to define annotation guidelines for each cluster.

```python
from goldener import (
    GoldClusterizer,
    GoldSKLearnClusteringTool,
    GoldDescriptor,
)
from sklearn.cluster import KMeans

# Reuse the descriptor from smart sampling (vectorizer included).
# dataset is user-supplied.
gd = GoldDescriptor(...)
n_clusters = 10
gcluster = GoldClusterizer(
    table_path="my_table_for_clusterization",
    clustering_tool=GoldSKLearnClusteringTool(KMeans(n_clusters=n_clusters)),
    result_key="cluster",
    vectorized_key=gd.result_key,
)

description = gd.describe_in_table(dataset)
clustered_table = gcluster.cluster_in_table(description, n_clusters=n_clusters)

for cluster_id in range(n_clusters):
    cluster_indices = GoldClusterizer.get_cluster_indices(
        clustered_table,
        cluster_key="cluster",
        cluster_idx=cluster_id,
        idx_key="idx",
    )

    # sample few samples and use them to define annotation guidelines for this cluster

```

## Reducing dimensionality

Depending on the dataset (size, data type, task), the computation tackled by Goldener can be quite resource intensive and time consuming. The dimensionality reduction aims to reduce the memory footprint and increase the speed for the downstream task. It can be quite useful to adapt the computation to the hardware constraints or access results in time constrained situation.

```python
import torch
from sklearn.decomposition import PCA
from goldener import GoldSKLearnReductionTool

# 50 embeddings of dimension 16
x = torch.randn(50, 16)

reducer = GoldSKLearnReductionTool(PCA(n_components=2))
x_reduced = reducer.fit_transform(x)  # shape: (50, 2)
```

See [Reducing the dimensionality of embeddings](docs/posts/GOLD_REDUCTION.md)
for the reduction API, fitting versus transforming new rows, and which estimators can map new vectors.

## Balancing batches during training

When training with randomly sampled batches, the content distribution within each batch can vary a lot —
some batches may end up overrepresenting certain types of data while barely including others. This imbalance
can hurt how well a model learns to recognize the underrepresented cases.

Goldener proposes a batch sampler grouping data into groups of similar content, and then drawing samples so each batch is spread across clusters as evenly as possible.

```python
from goldener import GoldClusterizedBatchSampler, GoldClusterizer, GoldDescriptor

# Reuse the descriptor and clusterizer from earlier examples.
# Configure the descriptor to vectorize its embeddings and match the clusterizer's vectorized_key.
# my_dataset is user-supplied.
gd = GoldDescriptor(...)
gc = GoldClusterizer(...)

batch_sampler = GoldClusterizedBatchSampler(
    dataset=my_dataset,
    batch_size=32,
    clusterizer=gc,
    descriptor=gd,
    n_clusters=10,
)
```

For a PyTorch `Subset`, both batch samplers pass the original samples to the descriptor’s `collate_fn`. Return a dictionary in sample order without `idx`. The sampler adds a local position for each occurrence, including repeated entries.

## Introduce atypical samples gradually

When a model is new to a dataset, less common examples can be harder to learn from at the start of training. A curriculum sampler can begin with the most typical embedding neighborhoods and admit more atypical samples over later epochs. Density provides an embedding-space estimate of how typical a sample is. It can differ from task difficulty.

```python
from torch.utils.data import DataLoader
from goldener import GoldDensityWeightsCurriculumBatchSampler, GoldDensityWeigher, GoldDescriptor, GoldTensorVectorizationTool, PacingFunction

# `embedder` is a configured embedding tool with batched channel-first output.
descriptor = GoldDescriptor(
    table_path="training_embeddings",
    embedder=embedder,
    vectorizer=GoldTensorVectorizationTool(),
)
weigher = GoldDensityWeigher(table_path="training_density", vectorized_key=descriptor.result_key)
sampler = GoldDensityWeightsCurriculumBatchSampler(
    training_data,
    batch_size=32,
    weigher=weigher,
    descriptor=descriptor,
    pacing=PacingFunction.LINEAR,
    start_ratio=0.3,
    full_data_epoch=10,
)
loader = DataLoader(training_data, batch_sampler=sampler)
for epoch in range(30):
    sampler.set_epoch(epoch)
    for batch in loader:
        ...
```

The sampler ranks samples once by their mean density score and grows the admitted prefix according to the pacing schedule.
To evaluate a schedule directly, use `PacingFunction.LINEAR.pacing_function(0.5)`,
which returns `0.5` halfway to the full-data epoch.

Follow a runnable example that plots which synthetic bicycle routes enter training over time. [Start training on typical routes, then bring in the detours](docs/posts/GOLD_DENSITY_CURRICULUM.md)

## Weighting samples by embedding density

`GoldDensityWeigher` gives larger scores to samples in sparse embedding neighborhoods.
Use it to explore loss weighting or sampling policies that emphasize underrepresented
patterns, including variation within a class. Sparsity is a representation-based
signal, not a calibrated measure of model difficulty or a guarantee of better generalization.

See [Weighting training samples by embedding density](docs/posts/GOLD_DENSITY_WEIGHING.md)
for a runnable example, the kNN scoring formula, training integration, and chunking
and restart limitations. Raw scores are stored per vector; retrieval defaults to
averaging by sample `idx`, then dividing by the maximum returned score.

```python
from goldener import (
    GoldDensityWeigher,
    GoldDescriptor,
    GoldTensorVectorizationTool,
    GoldVectorizer,
)

# Explicit vectorization stage: descriptor embeddings -> vectorized column.
# dataset, and embedder settings inside GoldDescriptor(...), are user-supplied.
described = GoldDescriptor(...).describe_in_table(dataset)
vectors = GoldVectorizer(
    table_path="my_table_for_vectorization",
    vectorizer=GoldTensorVectorizationTool(),
).vectorize_in_table(described)
weigher = GoldDensityWeigher(table_path="my_table_for_weights")
weighted = weigher.weigh_in_table(vectors)
sample_weights = GoldDensityWeigher.get_weights_per_idx(weighted)
```

## Predicting labels from annotated examples

If you've labeled part of a dataset, `GoldLabelPredictor` can suggest labels for the rest.
It uses embeddings to find similar annotated examples. Each neighbor votes for its labels,
and the scores show how many neighbors agree on each label. Use the suggestions to speed up
annotation and focus review on samples where neighbors disagree.

```python
from goldener import GoldKnnLabelPredictionTool, GoldLabelPredictor

# reference_vectors contains embeddings from labeled samples.
# reference_targets marks their labels, with one column per class.
# query_vectors is a PixelTable table of embeddings from unlabeled samples.
tool = GoldKnnLabelPredictionTool(k=5)
tool.fit(reference_vectors, reference_targets)
predictor = GoldLabelPredictor("label_predictions", predictor=tool)
predictions = predictor.predict_in_table(query_vectors)
```

The result table gives a score for each label based on votes from the five nearest annotated examples.

Try the predictor on synthetic audio clips and use the votes to decide which part of a recording to listen to first. [Which recordings contain an alarm?](docs/posts/GOLD_LABEL_PREDICTION.md)

## Finding model failures by semantic slice

Global metrics can hide groups of related examples where a model performs poorly. `GoldPredictionAnalyzer`
combines precomputed embeddings, cluster assignments, and per-vector losses or probabilities. It reports
the mean severity for each cluster and returns per-vector scores for member review.
The severity computation depends on the provided prediction and the mode of the `GoldPredictionAnalysisTool`.
The global severity is the mean of the severity per vector present in the cluster.

```python
from goldener import GoldPredictionAnalyzer, GoldHardPredictionAnalysisTool

analyzer = GoldPredictionAnalyzer(
    table_path="prediction_analysis",
    analyzer=GoldHardPredictionAnalysisTool(),
    vectorized_key="vectorized",
    prediction_key="loss",
    cluster_key="cluster",
)
analysis_table = analyzer.analyze_in_table(clustered_table)
analyses = analyzer.get_prediction_analyses(analysis_table)
```

The input table must keep one vector, prediction, cluster assignment, sample `idx`, and unique `idx_vector` per row.
Inspect the highest-severity clusters first (order followed by default), then review their highest-severity examples.

Use ten synthetic point clouds to tell an isolated mistake from a recurring one. [Which 3D scans does your model keep getting wrong?](docs/posts/GOLD_PREDICTION_ANALYSIS.md)

# Installation

Installing Goldener is as simple as running the following command:

```bash
pip install goldener
```

# Contribute

We welcome contributions to Goldener! Here's how you can help:

## Getting Started

1. Fork the repository
2. Clone your fork
3. Install the dependencies
4. Create your branch and make your proposals
5. Push to your fork and create a pull request
6. The PR will be automatically tested by GitHub Actions
7. A maintainer will review your PR and may request changes
8. Once approved, your PR will be merged

## Development

To set up the development environment:

1. Install `uv` if you haven't already:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Create and activate a virtual environment (optional but recommended):
```bash
uv venv
source .venv/bin/activate  # On Unix/macOS
```

3. Install development dependencies:
```bash
uv sync --all-extras  # Install all dependencies including development dependencies
```

4. Run tests:
```bash
uv run pytest tests/
```

5. Run type checking with mypy:
```bash
uv run mypy .
```

6. Run linting with ruff:
```bash
# Run all checks
uv run ruff check .

# Format code
uv run ruff format .
```

7. Set up pre-commit hooks:
```bash
# Install git hooks
uv run pre-commit install

# Run pre-commit on all files
uv run pre-commit run --all-files
```

The pre-commit hooks will automatically run:
- mypy for type checking
- ruff for linting and formatting

whenever you make a commit. Run tests separately with `uv run pytest tests/`.

8. Generate the developer API documentation:
```bash
./scripts/generate_api_docs.sh
```

The API documentation is generated with [pdoc](https://pdoc.dev) from the docstrings (Google style) into
`docs/api` (open `docs/api/index.html` in a browser). It is not committed: the website workflow regenerates it
from the deployed code.

## Release Process

To release a new version of the `goldener` package:
1. Create a new branch for the release: `git checkout -b release-vX.Y.Z`
2. Update the version `vX.Y.Z` in `pyproject.toml`
3. Run `uv sync` to update the lock file with the new version
4. Commit the changes with a message like `release vX.Y.Z`
5. Merge the branch into `main`
6. Trigger a new release on GitHub with the tag `vX.Y.Z`

Once the package is published on PyPI, the release workflow regenerates the API docs and uploads the website
to the hosting provider through SFTP: `docs/landing/index.html` as `index.html` at the root, `docs/api` as the
`api` folder and `docs/statics` as the `statics` folder. It requires, in the `website` environment of the repository,
the secrets `FTP_SERVER`, `FTP_USERNAME` and `FTP_PASSWORD`, the variable `SFTP_KNOWN_HOSTS` (the host key of the
server, as `ssh-keyscan` prints it, checked against the fingerprint given by the hosting provider), and optionally the
variable `FTP_SERVER_DIR` (the remote folder, ending with `/`, defaults to the home folder of the FTP account).
To update the website without a release (e.g. after a change of the landing page), run the `Update the website`
workflow manually from the Actions tab of the repository, on the branch or tag to publish.

# Contributors

<!-- readme: contributors -start -->
<table>
  <tr>
    <td align="center">
      <a href="https://github.com/abhiramvsmg">
        <img src="https://avatars.githubusercontent.com/u/141956198?v=4" width="100" alt="abhiramvsmg"/>
        <br />
        <sub><b>abhiramvsmg</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/AhmadBilalDSA">
        <img src="https://avatars.githubusercontent.com/u/315737484?v=4" width="100" alt="AhmadBilalDSA"/>
        <br />
        <sub><b>AhmadBilalDSA</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/AnayGarodia">
        <img src="https://avatars.githubusercontent.com/u/76836303?v=4" width="100" alt="AnayGarodia"/>
        <br />
        <sub><b>AnayGarodia</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/ariktadas144">
        <img src="https://avatars.githubusercontent.com/u/198923810?v=4" width="100" alt="ariktadas144"/>
        <br />
        <sub><b>ariktadas144</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/AshleyAHuang">
        <img src="https://avatars.githubusercontent.com/u/125787623?v=4" width="100" alt="AshleyAHuang"/>
        <br />
        <sub><b>AshleyAHuang</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/bfs2021">
        <img src="https://avatars.githubusercontent.com/u/101915083?v=4" width="100" alt="bfs2021"/>
        <br />
        <sub><b>bfs2021</b></sub>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/CyberKun">
        <img src="https://avatars.githubusercontent.com/u/186809931?v=4" width="100" alt="CyberKun"/>
        <br />
        <sub><b>CyberKun</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Dhruv06000">
        <img src="https://avatars.githubusercontent.com/u/196720010?v=4" width="100" alt="Dhruv06000"/>
        <br />
        <sub><b>Dhruv06000</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/emreocell">
        <img src="https://avatars.githubusercontent.com/u/73295089?v=4" width="100" alt="emreocell"/>
        <br />
        <sub><b>emreocell</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Golden007-prog">
        <img src="https://avatars.githubusercontent.com/u/140976895?v=4" width="100" alt="Golden007-prog"/>
        <br />
        <sub><b>Golden007-prog</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/HafidIdrissi">
        <img src="https://avatars.githubusercontent.com/u/57899900?v=4" width="100" alt="HafidIdrissi"/>
        <br />
        <sub><b>HafidIdrissi</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/inverteum">
        <img src="https://avatars.githubusercontent.com/u/11546520?v=4" width="100" alt="inverteum"/>
        <br />
        <sub><b>inverteum</b></sub>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/jason-scheffel">
        <img src="https://avatars.githubusercontent.com/u/80598885?v=4" width="100" alt="jason-scheffel"/>
        <br />
        <sub><b>jason-scheffel</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Josequevedov08">
        <img src="https://avatars.githubusercontent.com/u/170109140?v=4" width="100" alt="Josequevedov08"/>
        <br />
        <sub><b>Josequevedov08</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Julianovak">
        <img src="https://avatars.githubusercontent.com/u/166062739?v=4" width="100" alt="Julianovak"/>
        <br />
        <sub><b>Julianovak</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/LyViolz">
        <img src="https://avatars.githubusercontent.com/u/67195096?v=4" width="100" alt="LyViolz"/>
        <br />
        <sub><b>LyViolz</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/mangomac">
        <img src="https://avatars.githubusercontent.com/u/333602023?v=4" width="100" alt="mangomac"/>
        <br />
        <sub><b>mangomac</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Mr-Neutr0n">
        <img src="https://avatars.githubusercontent.com/u/64578610?v=4" width="100" alt="Mr-Neutr0n"/>
        <br />
        <sub><b>Mr-Neutr0n</b></sub>
      </a>
    </td>
  </tr>
  <tr>
    <td align="center">
      <a href="https://github.com/panosfrantzolas">
        <img src="https://avatars.githubusercontent.com/u/182676512?v=4" width="100" alt="panosfrantzolas"/>
        <br />
        <sub><b>panosfrantzolas</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/pre765">
        <img src="https://avatars.githubusercontent.com/u/199960263?v=4" width="100" alt="pre765"/>
        <br />
        <sub><b>pre765</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Sahilkumar-r">
        <img src="https://avatars.githubusercontent.com/u/324497447?v=4" width="100" alt="Sahilkumar-r"/>
        <br />
        <sub><b>Sahilkumar-r</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/SHEKHAR-Y">
        <img src="https://avatars.githubusercontent.com/u/242377436?v=4" width="100" alt="SHEKHAR-Y"/>
        <br />
        <sub><b>SHEKHAR-Y</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/TaniaW777">
        <img src="https://avatars.githubusercontent.com/u/200526578?v=4" width="100" alt="TaniaW777"/>
        <br />
        <sub><b>TaniaW777</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/Yann-CV">
        <img src="https://avatars.githubusercontent.com/u/54800486?v=4" width="100" alt="Yann-CV"/>
        <br />
        <sub><b>Yann-CV</b></sub>
      </a>
    </td>
  </tr>
</table>
<!-- readme: contributors -end -->
