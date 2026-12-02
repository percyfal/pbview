import _helpers
import numpy as np
import pbzarr
import pytest
import xarray as xr
import zarr

from pbview.storage import (
    array_names,
    arrays_using,
    drop_arrays,
    drop_dimension,
    layout,
    write_arrays,
)


@pytest.fixture
def path(tmp_path, sample_sets):
    p = tmp_path / "s.zarr"
    _helpers.make_store(p, sample_sets=sample_sets, with_sum=True)
    return p


def _array(n_columns=3, dim="col"):
    return xr.DataArray(
        np.ones((24, n_columns), dtype=np.int32),
        dims=("position", dim),
        coords={dim: [f"c{i}" for i in range(n_columns)]},
    )


def test_layout_has_one_column_per_inner_chunk():
    assert layout(100)["chunks"][1] == 1
    assert layout(100)["shards"][1] == 16
    assert layout(3)["shards"][1] == 3
    assert layout(0)["shards"][1] == 1


def test_write_arrays_refuses_to_change_an_array(path):
    with pytest.raises(ValueError, match="exists"):
        write_arrays(path, {"depth": _array(7, "sample")})


def test_write_arrays_replaces_on_request(path):
    labels = pbzarr.open(path)["sample_set"].values.tolist()
    new = _array(4, "sample_set").assign_coords(sample_set=labels)
    write_arrays(path, {"depth_sum": new}, replace=True)
    assert pbzarr.open(path)["depth_sum"].values.max() == 1  # was the sums


def test_write_arrays_with_layout(tmp_path):
    p = tmp_path / "s.zarr"
    _helpers.make_store(p)
    write_arrays(p, {"x": _array(3)}, encoding={"x": layout(3)})
    array = zarr.open_group(p, mode="r")["x"]
    assert array.chunks == (65_536, 1)
    assert array.shards == (16_777_216, 3)


def test_arrays_using_finds_labels_and_members(path):
    names = arrays_using(path, "sample_set")
    assert "sample_set" in names
    assert "sample_set_membership" in names
    assert "depth_sum" in names
    assert "depth" not in names


def test_drop_arrays_updates_the_metadata(path):
    assert drop_arrays(path, ["depth_sum", "not_there"]) == ["depth_sum"]
    assert "depth_sum" not in array_names(path)
    assert "depth_sum" not in pbzarr.open(path)  # consolidated metadata too
    assert drop_arrays(path, ["depth_sum"]) == []


def test_drop_dimension_removes_what_depends_on_it(path):
    drop_dimension(path, "sample_set")
    assert array_names(path) == ["contig_id", "contig_length", "depth", "sample"]
    store = pbzarr.open(path)
    assert "sample_set" not in store.dims


def test_lazy_arrays_are_written_in_whole_shards(tmp_path):
    # Dask chunks (5 positions) are smaller than a shard (16 positions)
    p = tmp_path / "s.zarr"
    _helpers.make_store(p)
    lazy = _array(3).chunk({"position": 5})
    encoding = {"x": {"chunks": (4, 1), "shards": (16, 3)}}
    write_arrays(p, {"x": lazy}, encoding=encoding)
    stored = pbzarr.open(p)["x"].values
    assert stored.shape == (24, 3)
    assert (stored == 1).all()


def test_lazy_arrays_are_written_in_whole_shards_in_every_dimension(tmp_path):
    # chunks of one column and one cutoff, as when layers are stacked
    p = tmp_path / "s.zarr"
    _helpers.make_store(p)
    cols = ["a", "b", "c"]
    arrays = [
        _array(1, "sample_set").assign_coords(sample_set=[c]).chunk({"position": 5})
        for c in cols
    ]
    stacked = xr.concat(arrays, dim="sample_set")
    cube = xr.concat([stacked, stacked], dim=xr.DataArray([3, 5], dims="cutoff"))
    cube = cube.transpose("position", "sample_set", "cutoff")
    write_arrays(p, {"x": cube}, encoding={"x": layout(3, 2)})
    stored = pbzarr.open(p)["x"]
    assert stored.dims == ("position", "sample_set", "cutoff")
    assert stored.shape == (24, 3, 2)
    assert (stored.values == 1).all()
