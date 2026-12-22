import gc

import pytest
import torch
import numpy as np

import pixeltable as pxt
from pixeltable.type_system import ArrayType

from goldener.pxt_utils import (
    create_pxt_table_from_sample,
    GoldPxtTorchDataset,
    get_expr_from_column_name,
    create_pxt_dirs_for_path,
    set_value_to_idx_rows,
    get_distinct_value_and_count_in_column,
    get_column_distinct_ratios,
    get_array_column_shapes_from_table,
    get_sample_row_from_idx,
    sample_indices_for_vectors,
    get_valid_table,
    make_batch_ready_for_table,
    get_pxt_table_primary_keys,
    check_pxt_table_has_primary_key,
    get_max_value_in_column,
    count_computed_elements,
    _check_goldener_metadata,
    get_chunk_view,
    validate_vector_column,
)


@pytest.fixture
def test_table():
    table_path = "test_pxt_utils.test_table"

    pxt.create_dir("test_pxt_utils", if_exists="ignore")
    sample = [{"data": np.random.rand(3, 8, 8).astype(np.float32), "idx": 0}]
    table = pxt.create_table(table_path, source=sample, if_exists="replace_force")

    yield table

    pxt.drop_dir("test_pxt_utils", force=True)


def test_sample_idx_for_vectors_preserves_requested_order():
    pxt.create_dir("test_pxt_utils_idx", if_exists="ignore")
    table = pxt.create_table(
        "test_pxt_utils_idx.vectors",
        source=[
            {"idx": 4, "idx_vector": 10},
            {"idx": 7, "idx_vector": 3},
            {"idx": 4, "idx_vector": 11},
        ],
        if_exists="replace_force",
    )
    try:
        ids = sample_indices_for_vectors(table, [11, 10, 3])
        assert torch.equal(ids, torch.tensor([4, 4, 7]))
        with pytest.raises(ValueError, match="missing sample idx"):
            sample_indices_for_vectors(table, [11, 99])
    finally:
        pxt.drop_dir("test_pxt_utils_idx", force=True)


class TestCreatePxtTableFromSample:
    def test_create_table_from_sample_with_torch_tensor(self):
        table_path = "test_create_from_sample.test_table"

        sample = {"data": torch.ones(3, 8, 8), "idx": 0}
        table = create_pxt_table_from_sample(
            table_path, sample, if_exists="replace_force"
        )

        assert table is not None
        assert table.columns() == ["data", "idx"]

        pxt.drop_dir("test_create_from_sample", force=True)

    def test_create_table_from_sample_with_numpy_array(self):
        table_path = "test_create_from_sample_np.test_table"

        sample = {"data": np.zeros((3, 8, 8), dtype=np.float32), "idx": 0}
        table = create_pxt_table_from_sample(
            table_path, sample, if_exists="replace_force"
        )

        assert table is not None
        assert table.columns() == ["data", "idx"]

        pxt.drop_dir("test_create_from_sample_np", force=True)

    def test_create_table_from_sample_with_add(self):
        table_path = "test_create_from_sample_np.test_table"

        sample = {"data": np.zeros((3, 8, 8), dtype=np.float32), "idx": 0}
        table = create_pxt_table_from_sample(
            table_path, sample, add={"new": 2}, if_exists="replace_force"
        )

        assert table is not None
        assert table.columns() == ["data", "idx", "new"]

        pxt.drop_dir("test_create_from_sample_np", force=True)

    def test_create_table_from_sample_with_unwrap(self):
        table_path = "test_create_from_sample_np.test_table"

        sample = {"data": np.zeros((3, 8, 8), dtype=np.float32), "idx": [0]}
        table = create_pxt_table_from_sample(
            table_path, sample, unwrap=True, if_exists="replace_force"
        )

        assert table is not None
        assert table.columns() == ["data", "idx"]

        pxt.drop_dir("test_create_from_sample_np", force=True)


class TestGoldPxtTorchDataset:
    def test_cache_cleanup(self, test_table):
        dataset = GoldPxtTorchDataset(test_table, keep_cache=False)
        cache_path = dataset.path

        assert cache_path.exists(), "Cache should exist after dataset creation"
        assert cache_path.is_dir(), "Cache should be a directory"

        del dataset
        gc.collect()

        assert not cache_path.exists(), (
            "Cache should be cleaned up after dataset deletion"
        )

    def test_dataset_iteration_with_shapes(self, test_table):
        shapes = get_array_column_shapes_from_table(test_table)

        dataset = GoldPxtTorchDataset(test_table)

        row_count = 0
        for item in iter(dataset):
            row_count += 1
            assert "data" in item, "Item should contain 'data' key"
            assert item["data"].shape == shapes["data"], (
                "Data should be reshaped correctly"
            )

        assert len(dataset) == row_count
        assert row_count == test_table.count()

    def test_dataset_with_query(self, test_table):
        shapes = get_array_column_shapes_from_table(test_table)

        test_table.insert(
            [
                {"data": np.zeros((3, 8, 8), dtype=np.float32), "idx": 1},
                {"data": np.zeros((3, 8, 8), dtype=np.float32), "idx": 2},
            ]
        )
        dataset = GoldPxtTorchDataset(test_table.where(test_table.idx == 0))

        row_count = 0
        for item in iter(dataset):
            row_count += 1
            assert "data" in item, "Item should contain 'data' key"
            assert item["data"].shape == shapes["data"], (
                "Data should be reshaped correctly"
            )

        assert len(dataset) == row_count
        assert row_count == 1
        assert test_table.count() == 3


class TestGetExprFromColumnName:
    def test_valid_column_name(self, test_table):
        col_expr = get_expr_from_column_name(test_table, "idx")
        assert col_expr is not None
        assert col_expr.display_str() == "idx"

    def test_invalid_column_name(self, test_table):
        with pytest.raises(ValueError, match="Column 'invalid_column' does not exist"):
            get_expr_from_column_name(test_table, "invalid_column")


class TestValidateVectorColumn:
    @pytest.mark.parametrize(
        "column_type, valid",
        [
            pytest.param(
                ArrayType(shape=(1,), dtype=np.dtype(np.float32), nullable=True),
                True,
                id="single-feature",
            ),
            pytest.param(
                ArrayType(shape=(None,), dtype=np.dtype(np.float32), nullable=True),
                True,
                id="unspecified-width",
            ),
            pytest.param(pxt.Float, False, id="scalar-column"),
            pytest.param(pxt.Array, False, id="unspecified-rank"),
            pytest.param(
                ArrayType(shape=(), dtype=np.dtype(np.float32), nullable=True),
                False,
                id="scalar-array",
            ),
            pytest.param(
                ArrayType(shape=(2, 3), dtype=np.dtype(np.float32), nullable=True),
                False,
                id="matrix-array",
            ),
            pytest.param(
                ArrayType(shape=(0,), dtype=np.dtype(np.float32), nullable=True),
                False,
                id="zero-width",
            ),
        ],
    )
    def test_column_shape(self, test_table, column_type, valid):
        test_table.add_column(features=column_type)

        if valid:
            validate_vector_column(test_table, "features")
        else:
            with pytest.raises(
                ValueError, match="vector column has an incompatible shape"
            ):
                validate_vector_column(test_table, "features")

    def test_missing_column(self, test_table):
        with pytest.raises(KeyError, match="missing_vector"):
            validate_vector_column(test_table, "missing_vector")


class TestCreatePxtDirsForPath:
    def test_multi_level_path(self):
        table_path = "test_dir1.test_dir2.test_table"
        pxt.drop_dir("test_dir1", force=True)

        create_pxt_dirs_for_path(table_path)

        dirs = pxt.list_dirs()
        assert "test_dir1" in dirs

        dirs = pxt.list_dirs("test_dir1")
        assert "test_dir1/test_dir2" in dirs

        pxt.drop_dir("test_dir1", force=True)


class TestSetValueToIdxRows:
    def test_set_value_to_multiple_rows(self):
        pxt.drop_dir("test_set_value", force=True)
        table_path = "test_set_value.test_table"

        pxt.create_dir("test_set_value", if_exists="ignore")
        samples = [
            {"idx": 0, "value": 1},
            {"idx": 1, "value": 2},
            {"idx": 2, "value": 3},
        ]
        table = pxt.create_table(table_path, source=samples)

        table.add_column(label=pxt.String)
        table.update({"label": "A"})

        set_value_to_idx_rows(
            table=table,
            col_expr=table.label,
            idx_expr=table.idx,
            indices={0, 2},
            value="B",
        )

        result_b = table.where(table.label == "B").select(table.idx).collect()
        idx_values = sorted([row["idx"] for row in result_b])
        assert idx_values == [0, 2]

        result_a = table.where(table.label == "A").select(table.idx).collect()
        assert len(result_a) == 1
        assert result_a[0]["idx"] == 1

        pxt.drop_dir("test_set_value", force=True)


class TestGetDistinctValueAndCountInColumn:
    def test_get_distinct_values(self):
        table_path = "test_distinct.test_table"

        pxt.create_dir("test_distinct", if_exists="ignore")
        samples = [
            {"idx": 0, "category": "A"},
            {"idx": 1, "category": "A"},
            {"idx": 2, "category": "B"},
            {"idx": 3, "category": "C"},
            {"idx": 4, "category": "C"},
            {"idx": 5, "category": "C"},
        ]
        table = pxt.create_table(table_path, source=samples)

        col_expr = get_expr_from_column_name(table, "category")
        result = get_distinct_value_and_count_in_column(table, col_expr)

        assert result == {"A": 2, "B": 1, "C": 3}
        pxt.drop_dir("test_distinct", force=True)


class TestGetColumnDistinctRatios:
    def test_get_ratios(self):
        table_path = "test_ratios.test_table"
        pxt.create_dir("test_ratios", if_exists="ignore")

        samples = [
            {"idx": 0, "category": "A"},
            {"idx": 1, "category": "A"},
            {"idx": 2, "category": "B"},
            {"idx": 3, "category": "B"},
        ]
        table = pxt.create_table(table_path, source=samples)

        col_expr = get_expr_from_column_name(table, "category")
        result = get_column_distinct_ratios(table, col_expr)

        assert "A" in result
        assert "B" in result
        assert result["A"] == 0.5
        assert result["B"] == 0.5

        pxt.drop_dir("test_ratios", force=True)


class TestGetSampleRowFromIdx:
    def test_get_sample_row(self, test_table):
        row = get_sample_row_from_idx(test_table, 0, expected_keys=["data"])
        assert row is not None
        assert "idx" in row
        assert row["idx"] == 0

    def test_no_sample(self):
        pxt.create_dir("test_sample_row", if_exists="ignore")
        table = pxt.create_table("test_sample_row.no_sample", source=[{"idx": 1}])

        with pytest.raises(ValueError, match="No sample found at the index 0."):
            get_sample_row_from_idx(table, 0)

        pxt.drop_dir("test_sample_row", force=True)

    def test_more_than_1_sample(self):
        pxt.create_dir("test_sample_row", if_exists="ignore")
        table = pxt.create_table(
            "test_sample_row.more_than_one", source=[{"idx": 0}, {"idx": 0}]
        )

        with pytest.raises(
            ValueError, match="Multiple samples found at the specified index."
        ):
            get_sample_row_from_idx(table, 0)

        pxt.drop_dir("test_sample_row", force=True)


class TestGetValidTable:
    def test_with_existing(self):
        pxt.create_dir("test_get_valid_view", if_exists="ignore")
        samples = [{"idx": 0, "a": 1, "b": 2}]
        table = pxt.create_table("test_get_valid_view.base_table", source=samples)

        out = get_valid_table(table, minimal_schema={"idx": pxt.Int})
        assert out is table

        pxt.drop_dir("test_get_valid_view", force=True)

    def test_existing_with_missing(self):
        pxt.create_dir("test_get_valid_view", if_exists="ignore")
        samples = [{"idx": 0, "a": 1, "b": 2}]
        table = pxt.create_table("test_get_valid_view.base_table", source=samples)

        with pytest.raises(ValueError, match="The table is missing required"):
            get_valid_table(table, minimal_schema={"not present": pxt.Int})

        pxt.drop_dir("test_get_valid_view", force=True)

    def test_with_path(self):
        table = get_valid_table(
            "test_get_valid_view.base_table", minimal_schema={"idx": pxt.Int}
        )

        assert table.columns() == ["idx"]
        pxt.drop_dir("test_get_valid_view", force=True)


class TestMakeBatchReadyForTable:
    def test_with_index_not_present(self):
        batch = {
            "data": np.random.rand(2, 8, 8).astype(np.float32),
            "idx": [0, 1],
            "extra": [10, 20],
        }

        batch_list = make_batch_ready_for_table(
            batch,
            to_insert=["data"],
            index_key="idx",
        )

        assert len(batch_list) == 2
        assert "data" in batch_list[0]
        assert "idx" in batch_list[0]
        assert "extra" not in batch_list[0]

    def test_with_no_index(self):
        batch = {"data": np.random.rand(2, 8, 8).astype(np.float32), "extra": [10, 20]}
        with pytest.raises(
            KeyError,
        ):
            make_batch_ready_for_table(
                batch,
                to_insert=["data"],
                index_key="idx",
            )


class TestGetPxtTablePrimaryKeys:
    def test_with_primary_key(self):
        pxt.drop_dir("unit_test", force=True)

        pxt.create_dir("unit_test", if_exists="ignore")
        table = pxt.create_table(
            "unit_test.table_with_pk",
            schema={"idx": pxt.Required[pxt.Int], "label": pxt.String},
            primary_key="idx",
        )

        pk = get_pxt_table_primary_keys(table)
        assert pk == set(["idx"])

        pxt.drop_dir("unit_test", force=True)

    def test_without_primary_key(self):
        pxt.drop_dir("unit_test", force=True)

        pxt.create_dir("unit_test", if_exists="ignore")
        table = pxt.create_table(
            "unit_test.table_with_pk",
            schema={"idx": pxt.Required[pxt.Int], "label": pxt.String},
        )

        pk = get_pxt_table_primary_keys(table)
        assert pk == set()

        pxt.drop_dir("unit_test", force=True)


class TestCheckPxtTableHasPrimaryKey:
    def test_with_primary_key(self):
        pxt.drop_dir("unit_test", force=True)

        pxt.create_dir("unit_test", if_exists="ignore")
        table = pxt.create_table(
            "unit_test.table_with_pk",
            schema={"idx": pxt.Required[pxt.Int], "label": pxt.String},
            primary_key="idx",
        )
        check_pxt_table_has_primary_key(table, set(["idx"]))

        pxt.drop_dir("unit_test", force=True)

    def test_without_primary_key(self):
        pxt.drop_dir("unit_test", force=True)

        pxt.create_dir("unit_test", if_exists="ignore")
        table = pxt.create_table(
            "unit_test.table_with_pk",
            schema={"idx": pxt.Required[pxt.Int], "label": pxt.String},
        )

        with pytest.raises(
            ValueError, match="does not have all specified columns as primary"
        ):
            check_pxt_table_has_primary_key(table, set(["idx"]))

        pxt.drop_dir("unit_test", force=True)


class TestGetMaxValueInColumn:
    def test_get_max_value(self):
        pxt.drop_dir("test_max_value", force=True)

        table_path = "test_max_value.test_table"

        pxt.create_dir("test_max_value", if_exists="ignore")
        samples = [
            {"idx": 0, "value": 10},
            {"idx": 1, "value": 20},
            {"idx": 2, "value": 15},
        ]
        table = pxt.create_table(table_path, source=samples)

        col_expr = get_expr_from_column_name(table, "value")
        max_value = get_max_value_in_column(table, col_expr)

        assert max_value == 20
        pxt.drop_dir("test_max_value", force=True)

    def test_with_not_int(self):
        pxt.drop_dir("test_max_value", force=True)

        table_path = "test_max_value.test_table"

        pxt.create_dir("test_max_value", if_exists="ignore")
        samples = [
            {"idx": 0, "value": 10.0},
            {"idx": 1, "value": 20.0},
            {"idx": 2, "value": 15.0},
        ]
        table = pxt.create_table(table_path, source=samples)

        col_expr = get_expr_from_column_name(table, "value")

        with pytest.raises(TypeError, match="The maximum value is not an integer"):
            get_max_value_in_column(table, col_expr)

        pxt.drop_dir("test_max_value", force=True)

    def test_with_empty_table(self):
        pxt.drop_dir("test_max_value", force=True)

        table_path = "test_max_value.test_table"

        pxt.create_dir("test_max_value", if_exists="ignore")

        table = pxt.create_table(table_path, schema={"idx": pxt.Int, "value": pxt.Int})

        col_expr = get_expr_from_column_name(table, "value")

        with pytest.raises(ValueError, match="The table is empty"):
            get_max_value_in_column(table, col_expr)

        pxt.drop_dir("test_max_value", force=True)


class TestRegisterGoldenerMetadata:
    def setup_method(self):
        pxt.drop_dir("unit_test", force=True)
        pxt.create_dir("unit_test", if_exists="ignore")

    def teardown_method(self):
        pxt.drop_dir("unit_test", force=True)

    @pytest.mark.parametrize(
        ("custom_metadata", "match"),
        [
            pytest.param(
                {"goldener": []}, "invalid Goldener metadata", id="invalid-namespace"
            ),
            pytest.param(
                {"goldener": {"doer-a": None}},
                "invalid metadata for",
                id="invalid-entry",
            ),
            pytest.param(
                {"goldener": {"doer-a": {"input_id": None, "input_type": "Dataset"}}},
                "has no stored input identifier",
                id="missing-input-id",
            ),
            pytest.param(
                {"goldener": {"doer-a": {"input_id": "dataset-a", "input_type": None}}},
                "has no stored input type",
                id="missing-input-type",
            ),
        ],
    )
    def test_rejects_invalid_entry(self, custom_metadata, match):
        table = pxt.create_table(
            "unit_test.table", schema={"idx": pxt.Int}, custom_metadata=custom_metadata
        )

        with pytest.raises(ValueError, match=match):
            _check_goldener_metadata(
                table,
                "unit_test.table",
                "doer-a",
                {
                    "input_id": "dataset-a",
                    "input_type": "Dataset",
                    "output_key": "result",
                },
                set(),
            )

    @pytest.mark.parametrize(
        ("metadata", "match"),
        [
            pytest.param(None, "without Goldener metadata", id="unregistered-results"),
            pytest.param(
                {"goldener": {"other-doer": {"output_key": "result"}}},
                "registered to another doer",
                id="registered-results",
            ),
        ],
    )
    def test_rejects_claiming_an_existing_results_column(self, metadata, match):
        table = pxt.create_table(
            "unit_test.table",
            source=[{"idx": 0, "result": 1}],
            custom_metadata=metadata,
        )

        with pytest.raises(ValueError, match=match):
            _check_goldener_metadata(
                table,
                "unit_test.table",
                "doer-a",
                {
                    "input_id": "dataset-a",
                    "input_type": "Dataset",
                    "output_key": "result",
                },
                set(),
            )
        assert table.get_metadata()["custom_metadata"] == metadata


class TestCountComputedElements:
    def setup_method(self):
        pxt.drop_dir("unit_test", force=True)
        pxt.create_dir("unit_test", if_exists="ignore")

    def teardown_method(self):
        pxt.drop_dir("unit_test", force=True)

    def test_counts_distinct_samples_with_a_value(self):
        table = pxt.create_table(
            "unit_test.table",
            source=[
                {"idx": 0, "value": 1.0},
                {"idx": 1, "value": None},
                {"idx": 2, "value": 2.0},
                {"idx": 2, "value": 3.0},
            ],
        )

        assert count_computed_elements(table, table.value, table.idx) == 2


class TestGetChunkView:
    def test_get_chunk_view_creates_view_if_not_exists(self, test_table):
        view = get_chunk_view(test_table)

        assert view is not None
        assert "chunk" in view.columns()

    def test_get_chunk_view_reuses_saved_values(self, test_table):
        view = get_chunk_view(test_table)
        view.update({"chunk": 7})

        reused = get_chunk_view(test_table)

        assert [row["chunk"] for row in reused.select(reused.chunk).collect()] == [7]
        assert "chunk" not in test_table.columns()

    @pytest.mark.parametrize(
        "additional_columns", [{}, {"chunk": pxt.Int, "extra": pxt.Int}]
    )
    def test_get_chunk_view_rejects_incompatible_existing_view(
        self, test_table, additional_columns
    ):
        pxt.create_view(
            "test_pxt_utils.test_table_chunks",
            test_table,
            additional_columns=additional_columns,
        )

        with pytest.raises(ValueError, match="has unexpected columns"):
            get_chunk_view(test_table)
