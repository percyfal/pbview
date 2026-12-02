import warnings
from pathlib import Path

import _helpers
import dask.array as da
import numpy as np
import pbzarr
import pytest
import zarr

from pbview.model.datastore import DataStore
from pbview.model.grouping import IDENTITY_DIM, ensure_all_set
from pbview.model.track import Track
from pbview.storage import write_arrays

INIT_SCENARIOS = {
    "raw": {},
    "with_sample_sets": {"sample_sets": True},
    "with_sum": {"with_sum": True},
    "with_sum_and_sample_sets": {"with_sum": True, "sample_sets": True},
    "with_missing": {"with_missing": True},
    "with_missing_and_sample_sets": {"with_missing": True, "sample_sets": True},
    "with_sum_and_missing": {"with_sum": True, "with_missing": True},
}


@pytest.mark.parametrize("scenario", INIT_SCENARIOS)
def test_datastore_init(make_datastore_path, scenario, sample_sets):
    kwargs = INIT_SCENARIOS[scenario]
    if kwargs.get("sample_sets"):
        kwargs["sample_sets"] = sample_sets
    path = make_datastore_path(**kwargs)
    ds = DataStore(path)
    assert isinstance(ds, DataStore)
    assert isinstance(ds.tracks, dict)
    assert len(ds.tracks) > 0
    for track_name, track in ds.tracks.items():
        assert isinstance(track_name, str)
        assert isinstance(track, Track)
    assert len(ds.genome.contigs) == 3
    assert ds.genome.size == 24


@pytest.fixture
def zarr_group(tmpdir_factory):
    p = Path(tmpdir_factory.mktemp("zarr"))
    zarr_group = zarr.group(store=str(p))
    zarr_group.create_array("float_data", data=np.random.random(100).astype(np.float32))
    zarr_group.create_array("int_data", data=np.random.randint(0, 100, 100))
    return p


@pytest.fixture
def datatree():
    depth = (10 * da.random.random((100, 10), chunks=(5, 5))).astype(np.uint8)
    return depth


def test_empty_store(tmpdir_factory):
    p = Path(tmpdir_factory.mktemp("store"))
    with pytest.raises((FileNotFoundError, pbzarr.PbzError)):
        DataStore(path=p)


def test_missing_store(tmp_path):
    with pytest.raises(FileNotFoundError):
        DataStore(path=tmp_path / "nothing")


def test_a_store_of_the_old_format_is_refused(tmp_path):
    # format 0.4: its own convention uuid, and one group for each track
    path = tmp_path / "old.zarr"
    group = zarr.open_group(path, mode="w")
    group.attrs.update(
        {
            "zarr_conventions": [{"uuid": "b7e3c1a2-5f4d-4e8a-9c1b-2d3e4f5a6b7c"}],
            "perbase:kind": "collection",
        }
    )
    group.create_group("depth")
    with pytest.raises(pbzarr.PbzError, match="0.4|legacy|format"):
        DataStore(path=path)


def test_generic_zarr_store(zarr_group):
    with pytest.raises(pbzarr.PbzError):
        DataStore(path=zarr_group)


def test_datastore_genome_coords(raw_ds):
    assert list(raw_ds.contigs) == [
        "chr1",
        "chr2",
        "chr10",
    ]
    assert list(raw_ds.offsets) == [
        0,
        10,
        18,
        24,
    ]


def test_identity_summary_has_no_derived_grouping(make_datastore):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Duplicate dimension")
        ds = make_datastore(with_sum=True)
    track = ds.tracks["depth_sum"]
    assert track.column_dim == IDENTITY_DIM
    assert list(track.groupings) == []


def test_universe_independent_of_listing_order(make_datastore_path, sample_sets):
    path = make_datastore_path(
        with_sum=True, with_missing=True, sample_sets=sample_sets
    )
    for _ in range(8):  # zarr listing order varies between opens
        ds = DataStore(path)
        assert ds._active_track == "depth"
        assert ds.samples.tolist() == [f"s{i}" for i in range(1, 8)]


def test_sample_sets_from_groupings(full_ds):
    assert full_ds.has_sample_sets
    assert full_ds.sample_set_names == ["ALL", "pop1", "pop2", "pop3"]
    assert full_ds.user_sample_set_names == ["pop1", "pop2", "pop3"]


def test_no_sample_sets_without_user_grouping(raw_ds):
    assert not raw_ds.has_sample_sets
    assert raw_ds.sample_set_names == ["ALL"]


def test_summaries_found_by_attrs(full_ds):
    s = full_ds.summaries_of("depth")
    assert s.sum is full_ds.tracks["depth_sum"]
    assert list(s.missingness) == [3]
    assert s.missingness[3] is full_ds.tracks["depth_missing_cutoff=3"]
    assert full_ds.summaries_of("depth_sum").sum is None
    assert full_ds.missing_cutoffs == [3]


RAW = _helpers.tiny_datatree()["depth"]["values"].values  # (position, sample)


def _store_with(path, sample_sets, summaries):
    """A store with sample sets and the summaries (name -> array) written to it"""
    _helpers.make_store(path, sample_sets=sample_sets)
    write_arrays(path, summaries)
    return DataStore(path)


def test_summaries_found_without_name_convention(tmp_path, sample_sets):
    membership = ensure_all_set(sample_sets)
    ds = _store_with(
        tmp_path / "s.zarr",
        sample_sets,
        {
            "coverage_totals": _helpers.sum_summary(RAW, membership),
            "gaps": _helpers.missingness_summary(RAW, membership, missing_cutoff=5),
        },
    )
    s = ds.summaries_of("depth")
    assert s.sum.name == "coverage_totals"
    assert list(s.missingness) == [5]


def test_summaries_not_found_by_name_alone(tmp_path, sample_sets):
    membership = ensure_all_set(sample_sets)
    summaries = {
        "depth_sum": _helpers.sum_summary(RAW, membership),
        "depth_missing_cutoff=3": _helpers.missingness_summary(RAW, membership),
    }
    for array in summaries.values():
        array.attrs.pop("pbview:source_track")  # no record of what they summarise
    ds = _store_with(tmp_path / "old.zarr", sample_sets, summaries)
    s = ds.summaries_of("depth")
    assert s.sum is None
    assert not s.missingness
    assert ds.missing_cutoffs == []


def test_raw_tracks_are_read_one_column_at_a_time(make_datastore):
    ds = make_datastore(with_sum=True, sample_sets=None)
    values = ds.tracks["depth"].data["values"].data
    assert values.chunksize[1] == 1
    assert values.numblocks[1] == ds.n_samples
    summary = ds.tracks["depth_sum"].data["values"].data
    assert summary.numblocks[1] == 1  # a few columns, read together


def test_a_selection_of_one_sample_touches_only_its_blocks(make_datastore):
    ds = make_datastore()
    track = ds.tracks["depth"]
    one = track.data.sel(sample=["s3"])["values"].data
    assert one.numblocks[1] == 1
    np.testing.assert_array_equal(
        one.compute()[:, 0], track.data["values"].sel(sample="s3").values
    )
