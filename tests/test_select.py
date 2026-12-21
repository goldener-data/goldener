import sys
from time import sleep
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

import torch
from pixeltable import Error
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import pixeltable as pxt
from torch.utils.data import Dataset

from goldener.clusterize import GoldClusteringTool, GoldSKLearnClusteringTool
from goldener.distance import DistanceType
from goldener.pxt_utils import GoldPxtTorchDataset
from goldener.reduce import GoldSKLearnReductionTool
from goldener.select import (
    ClusterComplexityType,
    GoldClusterComplexitySelectionTool,
    GoldSelector,
    GoldGreedyFarthestPointSelectionTool,
    GoldGreedyKCenterSelectionTool,
    WithinClusterSelectionStrategy,
)
from goldener.select import (
    GoldGreedyClosestPointSelectionTool,
    GoldGreedyKernelPointsSelectionTool,
    GoldZCoreSelectionTool,
)
from goldener.torch_utils import collate_keeping_sequences_as_sequences

if TYPE_CHECKING or sys.platform != "win32":
    from coreax.kernels import LinearKernel

requires_coreax = pytest.mark.skipif(
    sys.platform == "win32", reason="coreax is not installed on Windows"
)


class DummyDataset(Dataset):
    def __init__(self, samples):
        self._samples = samples

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        return (
            self._samples[idx].copy()
            if isinstance(self._samples[idx], dict)
            else self._samples[idx]
        )


@requires_coreax
class TestGoldSelector:
    def setup_method(self):
        pxt.drop_dir("unit_test", force=True)
        pxt.create_dir("unit_test", if_exists="ignore")

    def teardown_method(self):
        pxt.drop_dir("unit_test", force=True)

    def test_distribute_cannot_be_enabled(self):
        error = "Distributed processing is not implemented for GoldSelector"
        with pytest.raises(NotImplementedError, match=error):
            GoldSelector(
                table_path="unit_test.test_distribute",
                distribute=True,
            )

        selector = GoldSelector(table_path="unit_test.test_distribute")
        assert selector.distribute is False

        with pytest.raises(NotImplementedError, match=error):
            selector.distribute = True
        assert selector.distribute is False

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            pytest.param(
                {"selection_key": "idx"},
                r"selection_key='idx' collides with the identity column",
                id="key_is_identity",
            ),
            pytest.param(
                {"selection_key": "vectorized"},
                r"share the same column name: 'vectorized'",
                id="duplicate_keys",
            ),
            pytest.param(
                {"to_keep_schema": {"idx_vector": pxt.Int}},
                r"cannot redefine the identity columns \['idx_vector'\]",
                id="kept_identity",
            ),
        ],
    )
    def test_rejects_column_name_collisions(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            GoldSelector(table_path="unit_test.test_collisions", **kwargs)

    def test_collate_fn_defaults_to_collate_keeping_sequences_as_sequences(self):
        selector = GoldSelector(table_path="unit_test.select_default_collate")
        assert selector.collate_fn is collate_keeping_sequences_as_sequences

        def custom_collate_fn(batch):
            return batch

        selector = GoldSelector(
            table_path="unit_test.select_default_collate",
            collate_fn=custom_collate_fn,
        )
        assert selector.collate_fn is custom_collate_fn

    def test_selection_table_creation_from_table(self):
        src_path = "unit_test.src_table_input"
        desc_path = "unit_test.test_select_from_table"

        source_rows = [
            {
                "idx": 0,
                "vectorized": torch.zeros(1, 5).numpy(),
                "label": "dummy",
                "idx_vector": 0,
            },
            {
                "idx_vector": 1,
                "vectorized": torch.zeros(1, 5).numpy(),
                "label": "dummy",
                "idx": 0,
            },
        ]

        src_table = pxt.create_table(
            src_path, source=source_rows, if_exists="replace_force"
        )

        selector = GoldSelector(table_path=desc_path, allow_existing=False)

        pxt_table = selector.setup_selection_table(src_table)

        assert set(pxt_table.columns()) == {
            selector.selection_key,
            "idx",
            "idx_vector",
        }
        row_indices = [
            row["idx_vector"]
            for row in pxt_table.select(pxt_table.idx_vector).collect()
        ]
        assert set(row_indices) == {0, 1}

    def test_selection_table_from_table_when_missing_vectorized(self):
        src_path = "unit_test.src_table_invalid"
        src_table = pxt.create_table(
            src_path,
            source=[{"idx": 0, "notvec": [1, 2, 3]}],
            if_exists="replace_force",
        )

        selector = GoldSelector(table_path="unit_test.test_select", allow_existing=True)

        with pytest.raises(ValueError, match="does not contain the required column"):
            selector.setup_selection_table(src_table)

    def test_selection_table_from_table_when_invalid_old(self):
        src_path = "unit_test.src_table_invalid"
        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "idx_vector": 0,
                }
            ],
            primary_key="idx_vector",
            if_exists="replace_force",
        )

        selector = GoldSelector(table_path=src_path, allow_existing=True)

        with pytest.raises(ValueError, match="The table is missing required"):
            selector.setup_selection_table(src_table)

    def test_selection_table_from_dataset(self):
        table_path = "unit_test.test_select_initialize"

        sample = {
            "vectorized": torch.rand(1),
            "idx": 0,
        }
        dataset = DummyDataset([sample, sample])

        selector = GoldSelector(table_path=table_path, allow_existing=False)

        pxt_table = selector.setup_selection_table(dataset)

        assert set(pxt_table.columns()) == {
            selector.selection_key,
            selector.vectorized_key,
            "idx",
            "idx_vector",
        }
        row_indices = [
            row["idx_vector"]
            for row in pxt_table.select(pxt_table.idx_vector).collect()
        ]
        assert set(row_indices) == {0, 1}
        for row in pxt_table.collect():
            np.testing.assert_array_equal(
                row["vectorized"], sample["vectorized"].numpy()
            )

    def test_select_in_table_from_dataset(self, caplog: pytest.LogCaptureFixture):
        table_path = "unit_test.test_select_from_dataset"
        caplog.set_level("INFO", logger="goldener.select")

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=None
        )

        selection_table = selector.select_in_table(
            dataset, select_size=10, value="train"
        )
        assert any(
            "Starting coresubset selection for value 'train' with target count"
            in message
            for message in caplog.messages
        )
        assert all("label 'None'" not in message for message in caplog.messages)

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 10
        )

        # validate running with already filled work
        selector.select_in_table(dataset, select_size=10, value="train")

    def test_select_in_table_with_new_idx_vector(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [
                {"vectorized": torch.rand(5), "idx": idx, "idx_vector": idx}
                for idx in range(100)
            ]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=None
        )

        selection_table = selector.select_in_table(
            dataset, select_size=10, value="train"
        )
        selected_indices_1 = selector.get_selection_indices(
            selection_table, "train", selector.selection_key
        )
        assert len(selected_indices_1) == 10

        dataset = DummyDataset(
            [
                {"vectorized": torch.rand(5), "idx": idx, "idx_vector": 100 + idx}
                for idx in range(100)
            ]
        )
        selection_table = selector.select_in_table(
            dataset, select_size=20, value="train"
        )

        selected_indices_2 = selector.get_selection_indices(
            selection_table, "train", selector.selection_key
        )
        assert len(selected_indices_2) == 20
        assert selected_indices_1.issubset(selected_indices_2)

    def test_select_in_table_with_invalid_restriction_idx_key(self):
        table_path = "unit_test.test_select_invalid_restriction_idx_key"
        selector = GoldSelector(table_path=table_path)

        with pytest.raises(
            ValueError,
            match="restriction_idx_key must be either 'idx' or 'idx_vector'",
        ):
            selector.select_in_table(
                DummyDataset([]),
                select_size=1,
                value="train",
                restrict_to={0},
                restriction_idx_key="invalid",
            )

        with pytest.raises(Error):
            pxt.get_table(table_path)

    def test_select_in_table_with_valid_restriction_idx_key(self):
        table_path = "unit_test.test_select_restrict_idx"
        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(10)]
        )
        selector = GoldSelector(table_path=table_path, batch_size=5)

        selection_table = selector.select_in_table(
            dataset,
            select_size=2,
            value="train",
            restrict_to={2, 5, 7},
            restriction_idx_key="idx",
        )

        selected = selection_table.where(
            selection_table[selector.selection_key] == "train"
        ).collect()
        assert len(selected) == 2
        assert {row["idx"] for row in selected} <= {2, 5, 7}

    def test_select_in_table_with_wrong_size(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=None
        )

        with pytest.raises(
            ValueError, match="When select_size is a float, it must be in the range"
        ):
            selector.select_in_table(dataset, select_size=1.1, value="train")

        with pytest.raises(ValueError, match="select_size must be a positive integer"):
            selector.select_in_table(dataset, select_size=0, value="train")

    def test_select_in_table_from_dataset_with_ratio(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=None
        )

        selection_table = selector.select_in_table(
            dataset, select_size=0.1, value="train"
        )

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 10
        )

    def test_select_in_table_from_dataset_with_small_ratio(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx_sample": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=None
        )

        selection_table = selector.select_in_table(
            dataset, select_size=0.0001, value="train"
        )

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 1
        )

    def test_select_in_table_from_dataset_with_class(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [
                {
                    "vectorized": torch.rand(5),
                    "idx": idx % 200,
                    "label": str(idx % 2),
                    "idx_vector": idx,
                }
                for idx in range(1000)
            ]
        )

        selector = GoldSelector(
            table_path=table_path,
            allow_existing=True,
            label_key="label",
            batch_size=10,
            max_batches=None,
        )

        selection_table = selector.select_in_table(
            dataset,
            select_size=100,
            value="train",
        )

        assert selection_table.count() == 1000
        assert (
            len(
                selector.get_selection_indices(
                    selection_table,
                    "train",
                    selector.selection_key,
                    label_key=selector.label_key,
                    label_value="0",
                )
            )
            == 50
        )
        assert (
            len(
                selector.get_selection_indices(
                    selection_table,
                    "train",
                    selector.selection_key,
                    label_key=selector.label_key,
                    label_value="1",
                )
            )
            == 50
        )

    def test_select_in_table_from_dataset_with_excluded_labels(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [
                {
                    "vectorized": torch.rand(5),
                    "idx": idx,
                    "label": "excluded" if idx < 50 else "kept",
                    "idx_vector": idx,
                }
                for idx in range(100)
            ]
        )

        selector = GoldSelector(
            table_path=table_path,
            allow_existing=True,
            label_key="label",
            exclude_labels={"excluded"},
            batch_size=10,
        )

        selection_table = selector.select_in_table(
            dataset,
            select_size=10,
            value="train",
        )

        assert selection_table.count() == 50
        for row in selection_table.collect():
            assert row["label"] == "kept"

    def test_select_with_exclude_labels_without_label_key_raises(self):
        with pytest.raises(
            ValueError,
            match="If exclude_labels is provided, label_key must also be provided",
        ):
            GoldSelector(
                table_path="unit_test.test_select",
                exclude_labels={"excluded"},
            )

    def test_select_in_table_with_chunk(self):
        table_path = "unit_test.test_select_chunk"

        dataset = DummyDataset(
            [
                {
                    "vectorized": torch.rand(
                        5,
                    ),
                    "idx": idx,
                }
                for idx in range(100)
            ]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, chunk=26, batch_size=10
        )

        selection_table = selector.select_in_table(
            dataset, select_size=10, value="train"
        )

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 10
        )

    def test_select_in_table_with_reducer(self):
        table_path = "unit_test.test_select_reducer"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path,
            allow_existing=True,
            reducer=GoldSKLearnReductionTool(PCA(n_components=3)),
            batch_size=10,
        )

        selection_table = selector.select_in_table(
            dataset, select_size=10, value="train"
        )

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 10
        )

    def test_select_in_table_with_max_batches(self):
        table_path = "unit_test.test_select_max_batches"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=2
        )

        selection_table = selector.select_in_table(
            dataset, select_size=10, value="train"
        )

        assert selection_table.count() == 20
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 10
        )

    def test_select_in_table_with_restart_and_reducer(self):
        table_path = "unit_test.test_select_max_batches"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path,
            allow_existing=True,
            batch_size=10,
            reducer=GoldSKLearnReductionTool(PCA(n_components=3)),
            max_batches=2,
        )

        selector.select_in_table(dataset, select_size=10, value="train")

        selector.max_batches = None
        selection_table = selector.select_in_table(
            dataset, select_size=20, value="train"
        )

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 20
        )

    def test_select_in_table_with_restart(self):
        table_path = "unit_test.test_select_max_batches"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=True, batch_size=10, max_batches=2
        )

        selector.select_in_table(dataset, select_size=10, value="train")

        selector.max_batches = None
        selection_table = selector.select_in_table(
            dataset, select_size=20, value="train"
        )

        assert selection_table.count() == 100
        assert (
            selection_table.where(
                selection_table[selector.selection_key] == "train"
            ).count()
            == 20
        )

    def test_select_in_table_with_restart_disallowed(self):
        table_path = "unit_test.test_select_max_batches"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=2
        )

        selector.select_in_table(dataset, select_size=10, value="train")

        selector.max_batches = None

        # calling select_in_table when a table exists and allow_existing is False should raise
        with pytest.raises(
            ValueError, match="already exists while allow_existing is False"
        ):
            selector.select_in_table(dataset, select_size=20, value="train")

    def test_select_in_table_with_not_enough_sample(self):
        table_path = "unit_test.test_select_not_enough"
        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=2
        )

        # calling select_in_table when a table exists and allow_existing is False should raise
        with pytest.raises(
            ValueError, match="cannot be greater than the total number of samples"
        ):
            selector.select_in_table(dataset, select_size=21, value="train")

    def test_select_in_table_from_table(self):
        src_path = "unit_test.test_select_in_table"

        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "vectorized": torch.rand(5).numpy().astype(np.float32),
                    "idx": idx % 10,
                    "idx_vector": idx,
                }
                for idx in range(100)
            ],
            if_exists="replace_force",
            primary_key="idx_vector",
        )

        selector = GoldSelector(
            table_path="unit_test.test_select",
            allow_existing=True,
            batch_size=10,
            max_batches=2,
        )

        selector.select_in_table(src_table, select_size=3, value="train")

        selector.max_batches = None
        selection_table = selector.select_in_table(
            src_table, select_size=6, value="train"
        )

        assert selection_table.count() == 100
        assert (
            len(
                selector.get_selection_indices(
                    selection_table, "train", selector.selection_key
                )
            )
            == 6
        )

    def test_select_in_table_from_table_with_vectorized_included(self):
        src_path = "unit_test.test_select_in_table"

        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "vectorized": torch.rand(5).numpy().astype(np.float32),
                    "idx": idx % 10,
                    "idx_vector": idx,
                }
                for idx in range(100)
            ],
            if_exists="replace_force",
            primary_key="idx_vector",
        )

        selector = GoldSelector(
            table_path="unit_test.test_select",
            allow_existing=True,
            batch_size=10,
            max_batches=None,
            include_vectorized_in_table=True,
        )

        selection_table = selector.select_in_table(
            src_table, select_size=6, value="train"
        )

        assert selection_table.count() == 100
        assert (
            len(
                selector.get_selection_indices(
                    selection_table, "train", selector.selection_key
                )
            )
            == 6
        )

    @pytest.mark.parametrize("resume_from", ["table", "dataset"])
    def test_select_in_table_fills_vectors_of_existing_rows(self, resume_from):
        src_path = "unit_test.test_select_fill_vectors_src"

        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "vectorized": torch.rand(5).numpy().astype(np.float32),
                    "idx": idx % 10,
                    "idx_vector": idx,
                    "meta": f"row-{idx}",
                }
                for idx in range(100)
            ],
            if_exists="replace_force",
            primary_key="idx_vector",
        )

        # a first run that leaves a selection table without the vectorized column
        selector = GoldSelector(
            table_path="unit_test.test_select_fill_vectors",
            allow_existing=True,
            batch_size=10,
            max_batches=5,
            to_keep_schema={"meta": pxt.String},
        )
        partial_table = selector.select_in_table(
            src_table, select_size=3, value="train"
        )
        selected_before = selector.get_selection_indices(
            partial_table, "train", selector.selection_key
        )
        meta_before = {row["idx_vector"]: row["meta"] for row in src_table.collect()}

        # resuming with the vectors in the table fills the rows that were already there
        assert partial_table.count() == 50
        selector.include_vectorized_in_table = True
        selector.max_batches = None
        source = src_table
        reads = []
        if resume_from == "dataset":

            class CountingDataset(DummyDataset):
                def __getitem__(self, idx):
                    reads.append(idx)
                    return super().__getitem__(idx)

            source = CountingDataset([dict(row) for row in src_table.collect()])

        selection_table = selector.select_in_table(source, select_size=6, value="train")
        if resume_from == "dataset":
            assert reads == list(range(100))

        assert selection_table.count() == 100
        assert selector.vectorized_key in selection_table.columns()

        source_vectors = {
            row["idx_vector"]: row["vectorized"]
            for row in src_table.select(
                src_table.idx_vector, src_table.vectorized
            ).collect()
        }
        table_rows = selection_table.select(
            selection_table.idx_vector, selection_table.vectorized, selection_table.meta
        ).collect()
        assert len(table_rows) == 100
        for row in table_rows:
            assert row["vectorized"] is not None
            np.testing.assert_allclose(
                np.asarray(row["vectorized"]),
                np.asarray(source_vectors[row["idx_vector"]]),
            )
            assert row["meta"] == meta_before[row["idx_vector"]]

        # a second call changes nothing and duplicates nothing
        again = selector.select_in_table(src_table, select_size=6, value="train")
        assert again.count() == 100
        for row in again.select(again.idx_vector, again.vectorized).collect():
            np.testing.assert_allclose(
                np.asarray(row["vectorized"]),
                np.asarray(source_vectors[row["idx_vector"]]),
            )

        # the rows selected before the resume are still selected, and the new ones are added
        selected_after = selector.get_selection_indices(
            selection_table, "train", selector.selection_key
        )
        assert selected_before <= selected_after
        assert len(selected_after) == 6

    def test_select_in_table_rejects_rows_missing_from_source(self):
        src_path = "unit_test.test_select_fill_vectors_missing_src"

        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "vectorized": torch.rand(5).numpy().astype(np.float32),
                    "idx": idx % 10,
                    "idx_vector": idx,
                }
                for idx in range(30)
            ],
            if_exists="replace_force",
            primary_key="idx_vector",
        )

        selector = GoldSelector(
            table_path="unit_test.test_select_fill_vectors_missing",
            allow_existing=True,
            batch_size=10,
            max_batches=1,
        )
        selector.select_in_table(src_table, select_size=2, value="train")

        # one sample of the selection table is removed from the source before the vectors are added
        src_table.delete(where=src_table.idx_vector == 3)

        selector = GoldSelector(
            table_path="unit_test.test_select_fill_vectors_missing",
            allow_existing=True,
            batch_size=10,
            include_vectorized_in_table=True,
        )
        with pytest.raises(ValueError, match=r"cannot be filled: \[3\]"):
            selector.select_in_table(src_table, select_size=4, value="train")

    def test_select_in_dataset_from_dataset(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=2
        )

        dataset = selector.select_in_dataset(dataset, select_size=3, value="train")

        assert isinstance(dataset, GoldPxtTorchDataset)

        selected_count = 0
        total_count = 0
        already_selected = set()
        for item in dataset:
            total_count += 1
            if item["selected"] == "train" and item["idx"] not in already_selected:
                selected_count += 1
                already_selected.add(item["idx"])

        assert total_count == 20
        assert selected_count == 3

        dataset.keep_cache = False

    def test_select_from_dataset_with_restrict_to(self):
        table_path = "unit_test.test_restrict_to"

        dataset = DummyDataset(
            [
                {"vectorized": torch.rand(5), "idx": idx, "idx_vector": idx}
                for idx in range(20)
            ]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=None
        )

        dataset = selector.select_in_dataset(
            dataset, select_size=3, value="train", restrict_to={0, 1, 2, 3, 4}
        )

        selected_indices = set()
        for item in dataset:
            if item["selected"] == "train":
                selected_indices.add(item["idx_vector"])

        assert len(selected_indices) == 3
        assert selected_indices.issubset({0, 1, 2, 3, 4})

        dataset.keep_cache = False

    def test_select_from_table_with_restrict_to(self):
        src_path = "unit_test.src_table_restrict"
        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "vectorized": torch.rand(5).numpy().astype(np.float32),
                    "idx": idx,
                    "idx_vector": idx,
                }
                for idx in range(10)
            ],
            if_exists="replace_force",
            primary_key="idx_vector",
        )

        selector = GoldSelector(
            table_path="unit_test.test_select_from_table_restrict", allow_existing=True
        )

        result_table = selector.select_in_table(
            src_table, select_size=2, value="train", restrict_to={2, 5, 7}
        )

        assert result_table.count() == 10  # full table preserved

        selected_indices = selector.get_selection_indices(
            result_table, "train", selector.selection_key
        )
        assert len(selected_indices) == 2
        assert selected_indices.issubset({2, 5, 7})

    def test_select_in_dataset_with_restriction_idx_key(self):
        table_path = "unit_test.test_restriction_idx_key"

        dataset = DummyDataset(
            [
                {"vectorized": torch.rand(5), "idx": idx, "idx_vector": idx + 100}
                for idx in range(20)
            ]
        )
        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=None
        )
        dataset = selector.select_in_dataset(
            dataset,
            select_size=3,
            value="train",
            restrict_to={0, 1, 4},
            restriction_idx_key="idx",
        )
        selected_indices = set()
        selected_idx_vector = set()
        for item in dataset:
            if item["selected"] == "train":
                assert item["idx_vector"] == item["idx"] + 100
                selected_indices.add(item["idx"])
                selected_idx_vector.add(item["idx_vector"])

        assert len(selected_indices) == 3
        assert selected_indices.issubset({0, 1, 4})
        assert selected_idx_vector.issubset({100, 101, 104})

        dataset.keep_cache = False

    def test_select_in_dataset_with_restrict_to_exceeding_size(self):
        table_path = "unit_test.test_restrict_to"

        dataset = DummyDataset(
            [
                {"vectorized": torch.rand(5), "idx": idx, "idx_vector": idx}
                for idx in range(20)
            ]
        )
        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=None
        )

        with pytest.raises(
            ValueError, match="cannot be greater than the total number of samples"
        ):
            selector.select_in_dataset(
                dataset, select_size=5, value="train", restrict_to={0, 1, 2}
            )

    def test_select_in_table_from_dataset_with_already_selected(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [
                {
                    "vectorized": torch.rand(5),
                    "idx": idx,
                    "selected": "train" if idx % 10 else "val",
                }
                for idx in range(100)
            ]
        )

        selector = GoldSelector(
            table_path=table_path, allow_existing=False, batch_size=10, max_batches=2
        )

        with pytest.raises(
            ValueError,
            match=" selected samples for train, which is more than the requested",
        ):
            selector.select_in_table(dataset, select_size=15, value="train")

    def test_select_in_dataset_with_drop_table(self):
        table_path = "unit_test.test_select_from_dataset"

        dataset = DummyDataset(
            [{"vectorized": torch.rand(5), "idx": idx} for idx in range(100)]
        )

        selector = GoldSelector(
            table_path=table_path,
            allow_existing=False,
            batch_size=10,
            max_batches=2,
            drop_table=True,
        )

        dataset = selector.select_in_dataset(dataset, select_size=3, value="train")

        sleep(1)
        with pytest.raises(
            Error, match="Path 'unit_test.test_select_from_dataset' does not exist"
        ):
            pxt.get_table(table_path, if_not_exists="error")

        dataset.keep_cache = False

    def test_select_in_table_rejects_none_value(self):
        selector = GoldSelector(table_path="unit_test.test_reject_none")

        with pytest.raises(TypeError, match="value must be a non-null string"):
            selector.select_in_table(
                DummyDataset([{"vectorized": torch.rand(5), "idx": 0}]),
                select_size=1,
                value=None,
            )

    def test_get_selected_indices(self):
        src_path = "unit_test.test_select"

        src_table = pxt.create_table(
            src_path,
            source=[
                {
                    "vectorized": torch.rand(5).numpy().astype(np.float32),
                    "idx": idx,
                    "selected": "train" if idx < 50 else None,
                    "label": "value" if idx < 25 else "other",
                }
                for idx in range(100)
            ],
            if_exists="replace_force",
        )

        sample_indices = GoldSelector.get_selection_indices(
            table=src_table,
            value="train",
            selection_key="selected",
        )

        assert sample_indices == set(range(50))
        assert len(sample_indices) == GoldSelector.get_selection_count(
            table=src_table, value="train", selection_key="selected"
        )

        sample_indices = GoldSelector.get_selection_indices(
            table=src_table,
            value=None,
            selection_key="selected",
        )
        assert sample_indices == set(range(50, 100, 1))

        sample_indices = GoldSelector.get_selection_indices(
            table=src_table,
            value="train",
            selection_key="selected",
            label_key="label",
            label_value="value",
        )
        assert sample_indices == set(range(25))

        sample_indices = GoldSelector.get_selection_indices(
            table=src_table,
            value="train",
            selection_key="selected",
            label_key="label",
            label_value="other",
        )
        assert sample_indices == set(range(25, 50, 1))

        with pytest.raises(
            ValueError, match="label_key and label_value must be set together"
        ):
            GoldSelector.get_selection_indices(
                table=src_table,
                value="train",
                selection_key="selected",
                label_key="label",
                label_value=None,
            )

        with pytest.raises(
            ValueError, match="label_key and label_value must be set together"
        ):
            GoldSelector.get_selection_indices(
                table=src_table,
                value="train",
                selection_key="selected",
                label_key=None,
                label_value="other",
            )


class TestGoldGreedyClosestPointSelectionTool:
    def test_simple_selection(self) -> None:
        x = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyClosestPointSelectionTool(device="cpu")
        indices = tool.select(x, k=2)

        assert indices == [0, 1]

    def test_with_cosine_distance(self) -> None:
        x = torch.tensor(
            [[0.0, 1.0], [0.0, 2.0], [1.0, 0.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyClosestPointSelectionTool(
            device="cpu", distance=DistanceType.COSINE
        )
        indices = tool.select(x, k=2)

        assert indices == [0, 1]

    def test_select_all_points(self) -> None:
        x = torch.tensor(
            [[0.0], [1.0], [2.0], [3.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyClosestPointSelectionTool(device="cpu")
        indices = tool.select(x, k=x.size(0))

        assert indices == [0, 1, 2, 3]

    def test_with_k_greater_than_size(self) -> None:
        x = torch.tensor([[0.0], [1.0]], dtype=torch.float32)

        tool = GoldGreedyClosestPointSelectionTool(device="cpu")
        with pytest.raises(
            ValueError, match="k cannot be greater than the number of data points in x"
        ):
            tool.select(x, k=5)

    def test_rejects_1d_tensor(self) -> None:
        tool = GoldGreedyClosestPointSelectionTool(device="cpu")
        with pytest.raises(
            ValueError,
            match="GoldGreedyClosestPointSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10), k=2)

    def test_rejects_3d_tensor(self) -> None:
        tool = GoldGreedyClosestPointSelectionTool(device="cpu")
        with pytest.raises(
            ValueError,
            match="GoldGreedyClosestPointSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10, 5, 3), k=2)


class TestGoldGreedyFarthestPointSelectionTool:
    def test_simple_selection(self) -> None:
        x = torch.tensor(
            [[0.0, 0.0], [1.0, 1.0], [2.2, 2.2]],
            dtype=torch.float32,
        )

        tool = GoldGreedyFarthestPointSelectionTool(device="cpu")
        indices = tool.select(x, k=2)

        assert indices == [2, 0]

    def test_with_cosine(self) -> None:
        x = torch.tensor(
            [[0.0, 1.0], [0.0, 2.0], [1.0, 0.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyFarthestPointSelectionTool(
            device="cpu", distance=DistanceType.COSINE
        )
        indices = tool.select(x, k=2)

        assert indices == [2, 0]

    def test_select_all_points(self) -> None:
        x = torch.tensor(
            [[0.0], [1.0], [2.0], [3.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyFarthestPointSelectionTool(device="cpu")
        indices = tool.select(x, k=x.size(0))

        assert indices == [0, 1, 2, 3]

    def test_with_k_greater_than_size(self) -> None:
        x = torch.tensor([[0.0], [1.0]], dtype=torch.float32)

        tool = GoldGreedyFarthestPointSelectionTool(device="cpu")
        with pytest.raises(
            ValueError, match="k cannot be greater than the number of data points in x"
        ):
            tool.select(x, k=5)

    def test_rejects_1d_tensor(self) -> None:
        tool = GoldGreedyFarthestPointSelectionTool(device="cpu")
        with pytest.raises(
            ValueError,
            match="GoldGreedyFarthestPointSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10), k=2)

    def test_rejects_3d_tensor(self) -> None:
        tool = GoldGreedyFarthestPointSelectionTool(device="cpu")
        with pytest.raises(
            ValueError,
            match="GoldGreedyFarthestPointSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10, 5, 3), k=2)


class TestGoldGreedyKCenterSelectionTool:
    def test_simple_selection(self) -> None:
        x = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [3.0, 0.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyKCenterSelectionTool(device="cpu")
        indices = tool.select(x, k=2)

        assert indices == [3, 0]

    def test_cosine_distance(self) -> None:
        x = torch.tensor(
            [[0.0, 1.0], [0.0, 2.0], [3.0, 0.0], [1.0, 0.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyKCenterSelectionTool(
            device="cpu", distance=DistanceType.COSINE
        )
        indices = tool.select(x, k=2)

        assert indices == [0, 2]

    def test_select_all_points(self) -> None:
        x = torch.tensor(
            [[0.0], [1.0], [2.0], [3.0]],
            dtype=torch.float32,
        )

        tool = GoldGreedyKCenterSelectionTool(device="cpu")
        indices = tool.select(x, k=x.size(0))

        assert indices == [0, 1, 2, 3]

    def test_with_k_greater_than_size(self) -> None:
        x = torch.tensor([[0.0], [1.0]], dtype=torch.float32)

        tool = GoldGreedyKCenterSelectionTool(device="cpu")
        with pytest.raises(
            ValueError, match="k cannot be greater than the number of data points in x"
        ):
            tool.select(x, k=5)

    def test_rejects_1d_tensor(self) -> None:
        tool = GoldGreedyKCenterSelectionTool(device="cpu")
        with pytest.raises(
            ValueError,
            match="GoldGreedyKCenterSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10), k=2)

    def test_rejects_3d_tensor(self) -> None:
        tool = GoldGreedyKCenterSelectionTool(device="cpu")
        with pytest.raises(
            ValueError,
            match="GoldGreedyKCenterSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10, 5, 3), k=2)

    def test_selection_with_anchors(self) -> None:
        # 1D layout along x-axis: four points
        x = torch.tensor(
            [
                [0.0, 0.0],
                [10.0, 0.0],
                [2.0, 0.0],
                [20.0, 0.0],
            ],
            dtype=torch.float32,
        )

        # Two anchors between the points of x
        anchors = torch.tensor(
            [
                [0.5, 0.0],
                [2.5, 0.0],
            ],
            dtype=torch.float32,
        )

        tool = GoldGreedyKCenterSelectionTool(device="cpu")
        k = 2
        indices = tool.select(x, k=k, anchors=anchors)

        # We must select k distinct indices
        assert len(indices) == k
        assert len(set(indices)) == k

        # Indices must refer to rows in x (0..x_len-1)
        assert all(0 <= idx < x.size(0) for idx in indices)

        # In this symmetric 1D case we expect the extremes to be selected
        assert set(indices) == {1, 3}


class TestGoldGreedyKernelPointsSelectionTool:
    @requires_coreax
    def test_simple_usage(self) -> None:
        tool = GoldGreedyKernelPointsSelectionTool(
            feature_kernel=LinearKernel(output_scale=1, constant=0)
        )

        x = torch.arange(12, dtype=torch.float32).view(4, 3)
        k = 2

        indices = tool.select(x, k)

        assert len(indices) == k
        assert len(set(indices)) == k

    @requires_coreax
    def test_select_all_points_with_linear_kernel(self) -> None:
        tool = GoldGreedyKernelPointsSelectionTool(
            feature_kernel=LinearKernel(output_scale=1, constant=0)
        )

        x = torch.arange(12, dtype=torch.float32).view(4, 3)
        k = 4

        indices = tool.select(x, k)

        assert len(indices) == k
        assert len(set(indices)) == k

    @requires_coreax
    def test_with_k_greater_than_size(self) -> None:
        x = torch.tensor([[0.0], [1.0]], dtype=torch.float32)

        tool = GoldGreedyKernelPointsSelectionTool(
            feature_kernel=LinearKernel(output_scale=1, constant=0)
        )
        with pytest.raises(ValueError, match="k cannot be greater"):
            tool.select(x, k=5)

    @requires_coreax
    def test_rejects_1d_tensor(self) -> None:
        tool = GoldGreedyKernelPointsSelectionTool(
            feature_kernel=LinearKernel(output_scale=1, constant=0)
        )
        with pytest.raises(
            ValueError,
            match="GoldGreedyKernelPointsSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10), k=2)

    @requires_coreax
    def test_rejects_3d_tensor(self) -> None:
        tool = GoldGreedyKernelPointsSelectionTool(
            feature_kernel=LinearKernel(output_scale=1, constant=0)
        )
        with pytest.raises(
            ValueError,
            match="GoldGreedyKernelPointsSelectionTool must be a 2D floating tensor",
        ):
            tool.select(torch.randn(10, 5, 3), k=2)

    @pytest.mark.parametrize(
        ("build", "match"),
        [
            (
                lambda: GoldGreedyKernelPointsSelectionTool(feature_kernel=Mock()),
                "GoldGreedyKernelPointsSelectionTool is not available on Windows",
            ),
            (
                lambda: GoldSelector(table_path="unit_test.select_windows_default"),
                "GoldSelector needs an explicit selection_tool on Windows",
            ),
        ],
        ids=["tool", "selector_default_tool"],
    )
    def test_rejects_windows(self, monkeypatch, build, match) -> None:
        monkeypatch.setattr(sys, "platform", "win32")

        with pytest.raises(RuntimeError, match=match):
            build()


class TestGoldZCoreSelectionTool:
    def test_select_basic(self):
        device = torch.device("cpu")
        tool = GoldZCoreSelectionTool(
            device=device,
            distance=DistanceType.EUCLIDEAN,
            n_dim_for_score=2,
            n_random_anchors=10,
            n_redundancy=3,
            redundancy_scale=2,
            random_state=0,
        )
        x = torch.stack(
            [
                torch.tensor([0.0, 0.0]),
                torch.tensor([1.0, 0.0]),
                torch.tensor([0.0, 1.0]),
                torch.tensor([1.0, 1.0]),
            ]
        )

        k = 2
        indices = tool.select(x, k=k)

        assert isinstance(indices, list)
        assert len(indices) == k
        assert len(set(indices)) == k
        assert all(0 <= idx < len(x) for idx in indices)

    def test_select_k_equals_len(self):
        device = torch.device("cpu")
        tool = GoldZCoreSelectionTool(device=device, n_random_anchors=5, n_redundancy=2)
        x = torch.randn(5, 3)

        indices = tool.select(x, k=len(x))

        assert sorted(indices) == list(range(len(x)))

    def test_select_k_greater_than_len_raises(self):
        device = torch.device("cpu")
        tool = GoldZCoreSelectionTool(device=device, n_random_anchors=5, n_redundancy=2)
        x = torch.randn(4, 3)

        with pytest.raises(
            ValueError, match="k cannot be greater than the number of data points in x"
        ):
            tool.select(x, k=len(x) + 1)

    def test_select_reproducible_with_random_state(self):
        device = torch.device("cpu")
        x = torch.randn(20, 4)

        tool1 = GoldZCoreSelectionTool(
            device=device,
            n_dim_for_score=2,
            n_random_anchors=15,
            n_redundancy=5,
            random_state=123,
        )
        tool2 = GoldZCoreSelectionTool(
            device=device,
            n_dim_for_score=2,
            n_random_anchors=15,
            n_redundancy=5,
            random_state=123,
        )

        k = 5
        indices1 = tool1.select(x, k=k)
        indices2 = tool2.select(x, k=k)

        assert indices1 == indices2

    def test_select_random_state_replays_selection(self):
        device = torch.device("cpu")
        x = torch.randn(20, 4)

        tool = GoldZCoreSelectionTool(
            device=device,
            n_dim_for_score=2,
            n_random_anchors=15,
            n_redundancy=5,
            random_state=123,
        )

        initial = tool.random_state
        first = tool.select(x, k=5)
        assert tool.random_state != initial

        tool.update_random_state(initial)
        assert tool.random_state == initial
        assert tool.select(x, k=5) == first
        held = tool.random_state
        assert tool.random_state == held

    def test_select_n_dim_for_score_exceeds_feature_dim(self):
        device = torch.device("cpu")
        x = torch.randn(10, 3)
        tool = GoldZCoreSelectionTool(
            device=device,
            n_dim_for_score=5,
            n_random_anchors=8,
            n_redundancy=3,
            random_state=0,
        )

        with pytest.raises(
            ValueError,
            match="n_dim_for_score cannot be greater",
        ):
            tool.select(x, k=3)

    def test_select_with_cosine_distance(self):
        device = torch.device("cpu")
        x = torch.tensor(
            [[0.0, 1.0], [0.0, 2.0], [1.0, 0.0]],
            dtype=torch.float32,
        )

        tool = GoldZCoreSelectionTool(
            device=device,
            distance=DistanceType.COSINE,
            n_dim_for_score=2,
            n_random_anchors=2,
            n_redundancy=1,
            random_state=0,
        )
        indices = tool.select(x, k=2)

        assert len(indices) == 2

    def test_with_0_init(self):
        with pytest.raises(
            ValueError,
            match="n_dim_for_score must be a positive integer",
        ):
            GoldZCoreSelectionTool(
                device=torch.device("cpu"),
                n_dim_for_score=0,
                n_random_anchors=8,
                n_redundancy=3,
                random_state=0,
            )
        with pytest.raises(
            ValueError,
            match="n_random_anchors must be a positive integer",
        ):
            GoldZCoreSelectionTool(
                device=torch.device("cpu"),
                n_dim_for_score=2,
                n_random_anchors=0,
                n_redundancy=3,
                random_state=0,
            )

        with pytest.raises(
            ValueError,
            match="eps must be a positive float",
        ):
            GoldZCoreSelectionTool(
                device=torch.device("cpu"),
                n_dim_for_score=2,
                n_random_anchors=8,
                n_redundancy=3,
                random_state=0,
                eps=0,
            )


class FixedClusteringTool(GoldClusteringTool):
    def __init__(self, labels: list[int]) -> None:
        self._labels = labels
        self.last_n_clusters: int | None = None

    def fit(self, x: torch.Tensor, n_clusters: int) -> torch.Tensor:
        self.last_n_clusters = n_clusters
        return torch.tensor(self._labels, dtype=torch.long)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("predict not configured")


def _make_kmeans_clustering(random_state: int = 0) -> GoldSKLearnClusteringTool:
    return GoldSKLearnClusteringTool(KMeans(n_clusters=1), random_state=random_state)


class TestGoldClusterComplexitySelectionTool:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param(
                {"n_clusters": 0},
                "n_clusters must be a positive integer",
                id="n_clusters_zero",
            ),
            pytest.param(
                {"temperature": 0.0},
                "temperature must be finite and positive",
                id="temperature_zero",
            ),
            pytest.param(
                {"random_state": -1},
                "random_state must be a nonnegative integer",
                id="negative_random_state",
            ),
        ],
    )
    def test_invalid_init_raises(self, kwargs, match) -> None:
        with pytest.raises(ValueError, match=match):
            GoldClusterComplexitySelectionTool(
                clustering_tool=_make_kmeans_clustering(),
                **kwargs,
            )

    @pytest.mark.parametrize(
        ("x", "k", "n_clusters", "anchors", "match"),
        [
            pytest.param(
                torch.randn(5),
                2,
                None,
                None,
                "GoldClusterComplexitySelectionTool must be a 2D floating tensor",
                id="1d_x",
            ),
            pytest.param(
                torch.randn(4, 3),
                True,
                None,
                None,
                "k must be a positive integer",
                id="bool_k",
            ),
            pytest.param(
                torch.randn(4, 3),
                0,
                None,
                None,
                "k must be a positive integer",
                id="k_zero",
            ),
            pytest.param(
                torch.randn(4, 3),
                -2,
                None,
                None,
                "k must be a positive integer",
                id="k_negative",
            ),
            pytest.param(
                torch.randn(4, 3),
                5,
                None,
                None,
                "k cannot be greater than the number of data points in x",
                id="k_greater_than_len",
            ),
            pytest.param(
                torch.randn(4, 3),
                2,
                6,
                None,
                "n_clusters .* cannot be greater than the number of data points in x",
                id="n_clusters_greater_than_len",
            ),
            pytest.param(
                torch.randn(4, 3),
                2,
                None,
                torch.randn(2, 5),
                "anchors must have the same feature dimension as x",
                id="anchor_dim_mismatch",
            ),
        ],
    )
    def test_invalid_select_inputs_raise(
        self, x, k, n_clusters, anchors, match
    ) -> None:
        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=_make_kmeans_clustering(),
            n_clusters=n_clusters,
            random_state=0,
        )
        with pytest.raises(ValueError, match=match):
            tool.select(x, k=k, anchors=anchors)

    @pytest.mark.parametrize(
        "anchors",
        [
            pytest.param(None, id="without_anchors"),
            pytest.param(torch.randn(2, 4), id="with_anchors"),
        ],
    )
    def test_select_all_points_when_k_equals_len(
        self, anchors: torch.Tensor | None
    ) -> None:
        x = torch.randn(6, 4)
        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=_make_kmeans_clustering(),
            random_state=0,
        )
        assert tool.select(x, k=len(x), anchors=anchors) == list(range(len(x)))

    def test_default_n_clusters_single_empty_and_singleton_clusters(self) -> None:
        x = torch.randn(9, 3)
        clustering = FixedClusteringTool(labels=[0, 0, 0, 1, 1, 1, 2, 2, 2])
        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=clustering,
            n_clusters=None,
            random_state=0,
        )
        selected = tool.select(x, k=4)
        assert clustering.last_n_clusters == 3
        assert len(selected) == 4
        assert len(set(selected)) == 4

        x_single = torch.tensor(
            [[0.0, 0.0], [0.5, 0.0], [2.0, 0.0], [4.0, 0.0]],
            dtype=torch.float32,
        )
        tool_single = GoldClusterComplexitySelectionTool(
            clustering_tool=_make_kmeans_clustering(),
            n_clusters=1,
            distance=DistanceType.EUCLIDEAN,
            random_state=0,
        )
        selected_single = tool_single.select(x_single, k=2)
        assert len(selected_single) == 2
        assert len(set(selected_single)) == 2

        x_sparse = torch.tensor(
            [[0.0, 0.0], [10.0, 0.0], [12.0, 0.0], [14.0, 0.0], [16.0, 0.0]],
            dtype=torch.float32,
        )
        tool_sparse = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(labels=[0, 2, 2, 2, 2]),
            n_clusters=3,
            distance=DistanceType.EUCLIDEAN,
            temperature=0.1,
            random_state=0,
        )
        selected_sparse = tool_sparse.select(x_sparse, k=2)
        assert len(selected_sparse) == 2
        assert all(idx in {1, 2, 3, 4} for idx in selected_sparse)

    @pytest.mark.parametrize(
        ("complexity", "temperature"),
        [
            pytest.param(
                ClusterComplexityType.INTRA_DISTANCE, 0.5, id="intra_distance"
            ),
            pytest.param(
                ClusterComplexityType.INTER_AND_INTRA, 0.5, id="inter_and_intra"
            ),
            pytest.param(
                ClusterComplexityType.INTER_AND_INTRA,
                1e-9,
                id="tiny_temperature_no_overflow",
            ),
        ],
    )
    def test_complexity_proportional_budgeting(
        self,
        complexity: ClusterComplexityType,
        temperature: float,
    ) -> None:
        tight_cluster = torch.tensor(
            [[0.0, 0.0], [0.01, 0.0], [0.0, 0.01], [-0.01, 0.0], [0.0, -0.01]],
            dtype=torch.float32,
        )
        spread_cluster = torch.tensor(
            [[10.0, 0.0], [15.0, 0.0], [5.0, 0.0], [10.0, 5.0], [10.0, -5.0]],
            dtype=torch.float32,
        )
        x = torch.cat([tight_cluster, spread_cluster], dim=0)

        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(labels=[0] * 5 + [1] * 5),
            n_clusters=2,
            complexity=complexity,
            distance=DistanceType.EUCLIDEAN,
            temperature=temperature,
            random_state=0,
        )
        selected = tool.select(x, k=5)

        tight_selected = [idx for idx in selected if idx < 5]
        spread_selected = [idx for idx in selected if idx >= 5]
        assert len(selected) == 5
        assert len(set(selected)) == 5
        assert len(spread_selected) > len(tight_selected)

    def test_inter_and_intra_favors_isolated_cluster(self) -> None:
        offsets = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]],
            dtype=torch.float32,
        )
        x = torch.cat(
            [
                offsets,
                offsets + torch.tensor([2.0, 0.0]),
                offsets + torch.tensor([30.0, 0.0]),
            ],
            dim=0,
        )
        labels = [0] * 5 + [1] * 5 + [2] * 5

        tool_inter = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(labels=labels),
            n_clusters=3,
            complexity=ClusterComplexityType.INTER_AND_INTRA,
            distance=DistanceType.EUCLIDEAN,
            temperature=1.0,
            random_state=0,
        )
        selected_inter = tool_inter.select(x, k=6)
        assert sum(idx >= 10 for idx in selected_inter) > 2

        tool_intra = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(labels=labels),
            n_clusters=3,
            complexity=ClusterComplexityType.INTRA_DISTANCE,
            distance=DistanceType.EUCLIDEAN,
            temperature=1.0,
            random_state=0,
        )
        selected_intra = tool_intra.select(x, k=6)
        assert [
            sum(idx < 5 for idx in selected_intra),
            sum(5 <= idx < 10 for idx in selected_intra),
            sum(idx >= 10 for idx in selected_intra),
        ] == [2, 2, 2]

    def test_capping_and_surplus_redistribution(self) -> None:
        small_spread_cluster = torch.tensor(
            [[0.0, 0.0], [20.0, 0.0]], dtype=torch.float32
        )
        medium_cluster = torch.tensor(
            [[50.0, 0.0], [53.0, 0.0], [47.0, 0.0], [50.0, 3.0], [50.0, -3.0]],
            dtype=torch.float32,
        )
        tight_cluster = torch.tensor(
            [[100.0, 0.0], [100.01, 0.0], [99.99, 0.0], [100.0, 0.01], [100.0, -0.01]],
            dtype=torch.float32,
        )
        x = torch.cat([small_spread_cluster, medium_cluster, tight_cluster], dim=0)

        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(
                labels=[0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
            ),
            n_clusters=3,
            complexity=ClusterComplexityType.INTRA_DISTANCE,
            distance=DistanceType.EUCLIDEAN,
            temperature=0.5,
            random_state=0,
        )
        selected = tool.select(x, k=6)

        c0_sel = [idx for idx in selected if idx < 2]
        c1_sel = [idx for idx in selected if 2 <= idx < 7]
        c2_sel = [idx for idx in selected if idx >= 7]
        assert len(selected) == 6
        assert len(set(selected)) == 6
        assert len(c0_sel) == 2
        assert len(c1_sel) > len(c2_sel)

    @pytest.mark.parametrize(
        ("strategy", "x", "labels", "k", "expected"),
        [
            pytest.param(
                WithinClusterSelectionStrategy.DROP_PROTOTYPICAL,
                torch.tensor(
                    [[0.0, 0.0], [0.1, 0.0], [-0.1, 0.0], [5.0, 0.0], [-4.0, 0.0]],
                    dtype=torch.float32,
                ),
                [0, 0, 0, 0, 0],
                2,
                {3, 4},
                id="drop_prototypical",
            ),
            pytest.param(
                WithinClusterSelectionStrategy.KCENTER,
                torch.tensor(
                    [
                        [0.0, 0.0],
                        [1.0, 0.0],
                        [1.0, 0.0],
                        [3.0, 0.0],
                        [100.0, 0.0],
                        [101.0, 0.0],
                        [101.0, 0.0],
                        [103.0, 0.0],
                    ],
                    dtype=torch.float32,
                ),
                [0, 0, 0, 0, 1, 1, 1, 1],
                4,
                {0, 3, 4, 7},
                id="kcenter",
            ),
        ],
    )
    def test_deterministic_within_cluster_strategies(
        self,
        strategy: WithinClusterSelectionStrategy,
        x: torch.Tensor,
        labels: list[int],
        k: int,
        expected: set[int],
    ) -> None:
        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(labels=labels),
            n_clusters=len(set(labels)),
            within_cluster=strategy,
            distance=DistanceType.EUCLIDEAN,
            temperature=1.0,
            random_state=0,
        )
        selected = tool.select(x, k=k)
        assert len(selected) == k
        assert set(selected) == expected

    def test_within_cluster_random_reproducibility_and_state_replay(self) -> None:
        torch.manual_seed(7)
        x = torch.randn(24, 4)

        tool1 = GoldClusterComplexitySelectionTool(
            clustering_tool=_make_kmeans_clustering(random_state=42),
            n_clusters=3,
            within_cluster=WithinClusterSelectionStrategy.RANDOM,
            random_state=42,
        )
        tool2 = GoldClusterComplexitySelectionTool(
            clustering_tool=_make_kmeans_clustering(random_state=42),
            n_clusters=3,
            within_cluster=WithinClusterSelectionStrategy.RANDOM,
            random_state=42,
        )
        snapshot = tool1.random_state
        first = tool1.select(x, k=8)
        second_tool = tool2.select(x, k=8)

        assert len(first) == 8
        assert len(set(first)) == 8
        assert first == second_tool

        tool1.update_random_state(snapshot)
        assert tool1.select(x, k=8) == first

    @pytest.mark.parametrize(
        ("anchors", "strategy", "expected_c0_count", "expected_c1_count"),
        [
            pytest.param(
                torch.tensor([[0.5, 0.0], [1.5, 0.0]], dtype=torch.float32),
                WithinClusterSelectionStrategy.KCENTER,
                1,
                3,
                id="partial_anchor_coverage_kcenter",
            ),
            pytest.param(
                torch.tensor(
                    [[0.5, 0.0], [1.5, 0.0], [2.5, 0.0], [3.5, 0.0], [4.0, 0.0]],
                    dtype=torch.float32,
                ),
                WithinClusterSelectionStrategy.DROP_PROTOTYPICAL,
                0,
                4,
                id="oversaturated_cluster_redistributes_to_k",
            ),
        ],
    )
    def test_selection_with_anchors_preserves_k_and_rebalances(
        self,
        anchors: torch.Tensor,
        strategy: WithinClusterSelectionStrategy,
        expected_c0_count: int,
        expected_c1_count: int,
    ) -> None:
        c0 = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
            dtype=torch.float32,
        )
        c1 = torch.tensor(
            [[20.0, 0.0], [21.0, 0.0], [22.0, 0.0], [23.0, 0.0], [24.0, 0.0]],
            dtype=torch.float32,
        )
        x = torch.cat([c0, c1], dim=0)
        tool = GoldClusterComplexitySelectionTool(
            clustering_tool=FixedClusteringTool(labels=[0] * 5 + [1] * 5),
            n_clusters=2,
            within_cluster=strategy,
            distance=DistanceType.EUCLIDEAN,
            temperature=1.0,
            random_state=0,
        )

        selected = tool.select(x, k=4, anchors=anchors)

        c0_sel = [idx for idx in selected if idx < 5]
        c1_sel = [idx for idx in selected if idx >= 5]
        assert len(selected) == 4
        assert len(set(selected)) == 4
        assert len(c0_sel) == expected_c0_count
        assert len(c1_sel) == expected_c1_count

    @pytest.mark.parametrize(
        "chunk",
        [
            pytest.param(None, id="single_pass"),
            pytest.param(12, id="chunked_with_anchors"),
        ],
    )
    def test_integration_with_gold_selector(self, chunk: int | None) -> None:
        from goldener import (
            ClusterComplexityType as RootComplexityType,
            GoldClusterComplexitySelectionTool as RootExportedTool,
            WithinClusterSelectionStrategy as RootWithinStrategy,
        )

        assert RootExportedTool is GoldClusterComplexitySelectionTool
        assert RootComplexityType is ClusterComplexityType
        assert RootWithinStrategy is WithinClusterSelectionStrategy

        pxt.drop_dir("unit_test", force=True)
        pxt.create_dir("unit_test", if_exists="ignore")
        try:
            torch.manual_seed(0)
            dataset = DummyDataset(
                [{"vectorized": torch.randn(6), "idx": idx} for idx in range(25)]
            )
            tool = GoldClusterComplexitySelectionTool(
                clustering_tool=_make_kmeans_clustering(random_state=0),
                n_clusters=3,
                random_state=0,
            )
            selector = GoldSelector(
                table_path="unit_test.test_cluster_complexity_select",
                selection_tool=tool,
                chunk=chunk,
                batch_size=5,
                random_state=0,
            )
            table = selector.select_in_table(dataset, select_size=8, value="train")
            selected = GoldSelector.get_selection_indices(table, value="train")
            assert len(selected) == 8
            assert selected <= set(range(25))
        finally:
            pxt.drop_dir("unit_test", force=True)
