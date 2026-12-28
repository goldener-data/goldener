"""Goldener - Make your data even more valuable.

Goldener is a modality-agnostic library to orchestrate data during the full lifecycle of AI pipelines. All its
features rely on the same principle: the semantics of the data is described by embeddings extracted from
pre-trained/foundational models, and data-centric algorithms are applied on these embeddings.

The features are built as a pipeline of steps. The data processing steps (description, vectorization, clustering,
selection) store their results locally so that they can be stopped and restarted without recomputing what is
already done:

- `goldener.describe`: compute the embeddings of the samples of a dataset.
- `goldener.vectorize`: turn the embeddings into 2D vectors (one or multiple vectors per sample).
- `goldener.reduce`: reduce the dimension of the vectors.
- `goldener.clusterize`: group the vectors in clusters.
- `goldener.select`: select the most representative subset of samples.
- `goldener.split`: split a dataset in multiple sets (train, validation, test, ...).
- `goldener.organize`: balance training batches across clusters or introduce samples through a curriculum.
- `goldener.labelize`: predict class confidences from annotated reference vectors.
- `goldener.weigh`: compute per-sample weights from embedding-space density.
- `goldener.analyze`: analyze the predictions (loss or probability) of a model on a dataset.
- `goldener.match`: compare vector distributions with specialized tools.
- `goldener.profile`: estimate memory usage and recommend chunk sizes for tools.

Most of the main classes are re-exported at the root of the package, e.g. `from goldener import GoldSplitter`.
"""

from goldener.clusterize import (
    GoldClusteringTool,
    GoldSKLearnClusteringTool,
    GoldRandomClusteringTool,
    GoldClusterizer,
)
from goldener.describe import (
    GoldDescriptor,
)
from goldener.do import GoldTool
from goldener.analyze import (
    GoldHardPredictionAnalysisTool,
    GoldPredictionAnalysisTool,
    GoldPredictionAnalyzer,
    PredictionAnalysis,
)
from goldener.embed import (
    EmbeddingFusionStrategy,
    GoldEmbeddingFusionTool,
    GoldEmbeddingTool,
    GoldTorchEmbeddingTool,
    GoldTorchEmbeddingToolConfig,
    GoldMultiModalTorchEmbeddingTool,
)
from goldener.labelize import (
    GoldLabelPredictionTool,
    GoldKnnLabelPredictionTool,
    GoldLabelPredictor,
)
from goldener.match import (
    GoldDatasetMatchingTool,
    GoldMMDMatchingTool,
)
from goldener.organize import (
    GoldClusterizedBatchSampler,
    GoldDensityWeightsCurriculumBatchSampler,
    PacingFunction,
)
from goldener.novelty import (
    GoldNearestNeighborNoveltyScoringTool,
    GoldNoveltyScorer,
    GoldNoveltyScoringTool,
)
from goldener.profile import (
    GoldExtrapolator,
    GoldLinearExtrapolator,
    GoldMemoryEstimator,
    GoldQuadraticExtrapolator,
    MemoryEstimationResult,
)
from goldener.pxt_utils import GoldPxtTorchDataset
from goldener.reduce import (
    GoldReductionTool,
    GoldReductionToolWithFit,
    GoldSKLearnReductionTool,
    GoldTorchModuleReductionTool,
)
from goldener.select import (
    ClusterComplexityType,
    GoldClusterComplexitySelectionTool,
    GoldSelectionTool,
    GoldSelector,
    GoldGreedyClosestPointSelectionTool,
    GoldGreedyFarthestPointSelectionTool,
    GoldGreedyKCenterSelectionTool,
    GoldGreedyKernelPointsSelectionTool,
    WithinClusterSelectionStrategy,
)
from goldener.split import GoldSet, GoldSplitter
from goldener.torch_utils import ResetableTorchIterableDataset
from goldener.vectorize import (
    Filter2DWithCount,
    FilterLocation,
    Vectorized,
    GoldTensorVectorizationTool,
    GoldVectorizer,
)
from goldener.weigh import (
    GoldDensityWeighingTool,
    GoldKnnDensityWeighingTool,
    GoldTorchModuleDensityWeighingTool,
    GoldDensityWeigher,
)


__all__ = (
    "GoldDatasetMatchingTool",
    "GoldMMDMatchingTool",
    "GoldClusteringTool",
    "GoldSKLearnClusteringTool",
    "GoldRandomClusteringTool",
    "GoldClusterizer",
    "GoldDescriptor",
    "GoldPredictionAnalysisTool",
    "GoldHardPredictionAnalysisTool",
    "GoldPredictionAnalyzer",
    "PredictionAnalysis",
    "EmbeddingFusionStrategy",
    "GoldEmbeddingFusionTool",
    "GoldEmbeddingTool",
    "GoldTorchEmbeddingTool",
    "GoldTorchEmbeddingToolConfig",
    "GoldMultiModalTorchEmbeddingTool",
    "GoldClusterizedBatchSampler",
    "GoldDensityWeightsCurriculumBatchSampler",
    "PacingFunction",
    "GoldNoveltyScoringTool",
    "GoldNearestNeighborNoveltyScoringTool",
    "GoldNoveltyScorer",
    "GoldExtrapolator",
    "GoldLinearExtrapolator",
    "GoldMemoryEstimator",
    "GoldQuadraticExtrapolator",
    "GoldTool",
    "MemoryEstimationResult",
    "GoldPxtTorchDataset",
    "GoldReductionTool",
    "GoldReductionToolWithFit",
    "GoldSKLearnReductionTool",
    "GoldTorchModuleReductionTool",
    "ClusterComplexityType",
    "GoldClusterComplexitySelectionTool",
    "WithinClusterSelectionStrategy",
    "GoldSelectionTool",
    "GoldSelector",
    "GoldGreedyClosestPointSelectionTool",
    "GoldGreedyFarthestPointSelectionTool",
    "GoldGreedyKCenterSelectionTool",
    "GoldGreedyKernelPointsSelectionTool",
    "GoldSet",
    "GoldSplitter",
    "ResetableTorchIterableDataset",
    "Filter2DWithCount",
    "FilterLocation",
    "Vectorized",
    "GoldTensorVectorizationTool",
    "GoldVectorizer",
    "GoldDensityWeighingTool",
    "GoldKnnDensityWeighingTool",
    "GoldTorchModuleDensityWeighingTool",
    "GoldDensityWeigher",
    "GoldLabelPredictionTool",
    "GoldKnnLabelPredictionTool",
    "GoldLabelPredictor",
)
