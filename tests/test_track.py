import dataclasses

import _helpers
import dask
import numpy as np
import pytest
import xarray as xr

from pbview import config
from pbview.model.coordinates import (
    ColumnSelection,
    Coordinates,
    PositionIntervals,
    ResolvedSelection,
)
from pbview.model.grouping import IDENTITY_DIM, ensure_all_set
from pbview.model.track import (
    MissingSummaryError,
    Summaries,
    Track,
    _isel_intervals,
    resolve_columns,
)

N = 24


@pytest.fixture
def dataset() -> xr.Dataset:
    """Dataset fixture"""
    values = np.arange(2 * N).reshape(2, N)
    return xr.Dataset(
        {"values": (("sample", "position"), values)},
        coords={
            "sample": np.array(["s1", "s2"]),
            "contigs": np.array(["chr1", "chr2", "chr10"]),
            "offsets": np.array([0, 10, 18, 24]),
        },
    )


@pytest.fixture
def d1() -> xr.DataTree:
    """Track data fixture"""
    values = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    contigs = np.array(["chr1", "chr2"])
    offsets = np.array([0, 2, 3])
    samples = np.array(["s1", "s2", "s3"])
    return _helpers.make_track_group(
        values=values, contigs=contigs, offsets=offsets, column_values=samples
    )


def test_track_init(d1):
    t = Track("test_track", d1)
    assert t.name == "test_track"
    assert t.column_dim == "sample"
    assert np.array_equal(t.columns, ["s1", "s2", "s3"])
    assert np.array_equal(t.data.position.values, [0, 1, 2])


@pytest.fixture()
def track(full_ds):
    return full_ds.tracks["depth"]


@pytest.fixture()
def coord():
    return Coordinates()


@pytest.fixture()
def genome(full_ds):
    return full_ds.genome


def test_default_coord(track, coord, genome):
    assert track.name == "depth"
    data = track.select(coord.with_samples(None).resolve_for(track, genome))
    assert data.sizes["position"] == 24
    assert data.sizes["sample"] == 7
    assert data.sizes["contig"] == 3
    assert data.sizes["contig_boundary"] == 4


def test_select_with_contigs(track, coord, genome):
    def n_positions(c):
        return track.select(c.resolve_for(track, genome)).sizes["position"]

    assert n_positions(coord.with_contigs(["chr1"])) == 10
    assert n_positions(coord.with_contigs(["chr2"])) == 8
    with pytest.raises(KeyError):
        coord.with_contigs(["chr4"]).resolve_for(track, genome)


def test_select_columns_and_positions(track, coord, genome):
    c = coord.with_sample_sets(["pop2"]).with_contigs(["chr2"])
    data = track.select(c.resolve_for(track, genome))
    assert data["sample"].values.tolist() == ["s4", "s5"]
    assert data["values"].shape == (8, 2)  # (position, sample)


def test_select_empty_columns(track, coord, genome):
    data = track.select(coord.with_samples(()).resolve_for(track, genome))
    assert data.sizes["sample"] == 0


def test_select_rejects_other_column_dim(track):
    resolved = ResolvedSelection(PositionIntervals(((0, 24),)), "sample_set", ("ALL",))
    with pytest.raises(ValueError, match="column dim"):
        track.select(resolved)


def test_lru_cache(track, coord, genome):
    resolved = coord.resolve_for(track, genome)
    # the cache of a method is shared by all instances, and other tests
    # add to its counters: count the hits made here
    start = track._coverage_hist_cached.cache_info().hits

    def hits():
        return track._coverage_hist_cached.cache_info().hits - start

    bins = np.arange(0, 11)
    track.coverage_hist(bins=bins, resolved=resolved)
    assert hits() == 0
    track.coverage_hist(bins=bins, resolved=resolved)
    assert hits() == 1
    bins = np.arange(0, 10)
    track.coverage_hist(bins=bins, resolved=resolved)
    assert hits() == 1
    track.coverage_hist(bins=bins, resolved=resolved)
    assert hits() == 2


@pytest.mark.parametrize(
    "contigs,expected",
    [
        (None, 3),
        (("chr1",), 1),
    ],
)
def test_coverage_hist(contigs, expected, track, coord, genome):
    bins = np.arange(0, 11)
    resolved = coord.with_contigs(contigs).resolve_for(track, genome)
    data, _ = track.coverage_hist(bins=bins, resolved=resolved)
    assert data[0] == expected


@pytest.mark.parametrize("cutoff,expected", [(0, 3), (2, 3), (10, 3)])
def test_missingness_hist(cutoff, expected, track, coord, genome):
    resolved = coord.resolve_for(track, genome)
    data, _ = track.missingness_hist(resolved=resolved, missing_cutoff=cutoff)
    assert data[-1] == expected


def test_optimal_chunking(track):
    cs = track._optimal_chunks("sample")
    assert cs["sample"] == -1
    cs = track._optimal_chunks("position")
    assert cs["position"] == -1


def test_contig_mean_sum_coverage(track):
    np.testing.assert_allclose(
        track.contig_mean_coverage("ALL"),
        [135.6, 118.25, 106.16666667],
        rtol=1e-5,
    )


def test_from_tree_raw_is_none():
    depth = xr.Dataset(
        {"depth": (("position", "sample"), np.zeros((24, 7), dtype=np.uint32))},
        coords={"sample": ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]},
    )
    raw = xr.DataTree.from_dict(
        {
            "/depth": depth,
        }
    )
    track = Track.from_tree(name="depth", data=raw["depth"], raw=None)
    assert track.groupings["identity"].shape == (7, 1)


def test_from_tree_finds_meta(sample_sets):
    ss = xr.Dataset({"sample_set_membership": ensure_all_set(sample_sets)})
    depth = xr.Dataset(
        {"depth": (("position", "sample"), np.zeros((24, 7), dtype=np.uint32))},
        coords={"sample": ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]},
    )

    raw = xr.DataTree.from_dict(
        {
            "/depth": depth,
            "/depth/_meta/column_groupings": ss,
        }
    )
    track = Track.from_tree(name="depth", data=raw["depth"], raw=raw)
    assert list(track.groupings.keys()) == ["identity", "sample_set"]
    da = track.groupings["sample_set"]
    assert da.name == "sample_set_membership"
    assert da.dims == ("sample", "sample_set")


# FIXME: parametrize these tests on Dataset / DataArray
def test_whole_genome_is_noop(dataset):
    result = _isel_intervals(dataset, PositionIntervals(((0, N),)))
    xr.testing.assert_equal(result, dataset)
    result = _isel_intervals(dataset["values"], PositionIntervals(((0, N),)))
    xr.testing.assert_equal(result, dataset["values"])


def test_single_interval(dataset):
    result = _isel_intervals(dataset, PositionIntervals(((10, 18),)))
    assert result.sizes["position"] == 8
    np.testing.assert_array_equal(result["values"], dataset["values"].values[:, 10:18])
    result = _isel_intervals(dataset["values"], PositionIntervals(((10, 18),)))
    assert result.sizes["position"] == 8
    np.testing.assert_array_equal(result, dataset["values"].values[:, 10:18])


def test_non_adjacent_intervals_concat_in_order(dataset):
    result = _isel_intervals(dataset, PositionIntervals(((0, 10), (18, 24))))
    expected = np.concatenate(
        [dataset["values"].values[:, 0:10], dataset["values"].values[:, 18:24]], axis=1
    )
    assert result.sizes["position"] == 16
    np.testing.assert_array_equal(result["values"], expected)
    assert list(result["sample"].values) == ["s1", "s2"]


def test_non_adjacent_intervals_of_a_data_array(dataset):
    # xarray refuses data_vars when it concatenates DataArrays
    result = _isel_intervals(dataset["values"], PositionIntervals(((0, 10), (18, 24))))
    expected = np.concatenate(
        [dataset["values"].values[:, 0:10], dataset["values"].values[:, 18:24]], axis=1
    )
    assert result.dims == dataset["values"].dims
    np.testing.assert_array_equal(result, expected)
    assert list(result["sample"].values) == ["s1", "s2"]


def test_empty_intervals(dataset):
    result = _isel_intervals(dataset, PositionIntervals(()))
    assert result.sizes["position"] == 0
    assert "values" in result.data_vars


@pytest.mark.parametrize("sels", [(()), (tuple([ColumnSelection("sample")]))])
def test_resolve_columns_empty_selection(sels):
    universe = (
        "s1",
        "s2",
        "s3",
    )
    result = resolve_columns(
        selections=sels,
        column_dim="sample",
        universe=universe,
    )
    assert result == universe


@pytest.mark.parametrize(
    "sels,expected",
    [
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        labels=(
                            "s1",
                            "s3",
                        ),
                    )
                ]
            ),
            ("s1", "s3"),
        ),
        (tuple([ColumnSelection("sample", labels=())]), ()),
    ],
)
def test_resolve_columns_sample_selection(sels, expected):
    universe = ("s1", "s2", "s3")
    result = resolve_columns(selections=sels, column_dim="sample", universe=universe)
    assert result == expected


def test_resolve_columns_unknown_raises():
    universe = ("s1", "s2", "s3")
    with pytest.raises(ValueError):
        resolve_columns(
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        labels=(
                            "s1",
                            "s4",
                        ),
                    )
                ]
            ),
            "sample",
            universe,
        )


@pytest.fixture
def tiny_grouping():
    samples = ["s1", "s2", "s3", "s4", "s5"]
    sample_sets = ["pop1", "pop2"]
    data = np.array([[True, False]] * 3 + [[False, True]] * 2)
    grouping = xr.DataArray(
        data=data,
        dims=("sample", "sample_set"),
        coords={"sample": samples, "sample_set": sample_sets},
    )
    return samples, sample_sets, {"sample_set": grouping}


@pytest.mark.parametrize(
    "sels,expected",
    [
        (tuple([ColumnSelection("sample_set", labels=("pop1",))]), ("s1", "s2", "s3")),
        (tuple([ColumnSelection("sample_set", labels=("pop2",))]), ("s4", "s5")),
    ],
)
def test_resolve_columns_sample_set_to_sample_projection(sels, expected, tiny_grouping):
    samples, _, grouping = tiny_grouping
    result = resolve_columns(sels, "sample", samples, grouping)
    assert result == expected


def test_resolve_columns_sample_to_sample_set_projection_is_noop(tiny_grouping):
    _, sample_sets, grouping = tiny_grouping
    result = resolve_columns(
        tuple([ColumnSelection("sample", ("s1", "s2", "s3"))]),
        "sample_set",
        sample_sets,
        grouping,
    )
    assert list(result) == sample_sets


@pytest.mark.parametrize(
    "sels,expected",
    [
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        (
                            "s1",
                            "s2",
                        ),
                    ),
                    ColumnSelection("sample_set", ("pop1",)),
                ]
            ),
            ("s1", "s2"),
        ),
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        (
                            "s1",
                            "s2",
                        ),
                    ),
                    ColumnSelection("sample_set", ("pop2",)),
                ]
            ),
            (),
        ),
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        (
                            "s1",
                            "s2",
                            "s4",
                        ),
                    ),
                    ColumnSelection("sample_set", ("pop2",)),
                ]
            ),
            ("s4",),
        ),
    ],
)
def test_resolve_columns_sample_and_sample_set_selection(sels, expected, tiny_grouping):
    samples, _, grouping = tiny_grouping
    result = resolve_columns(sels, "sample", samples, grouping)
    assert result == expected


@pytest.mark.parametrize(
    "sels,expected",
    [
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        (
                            "s1",
                            "s2",
                        ),
                    ),
                    ColumnSelection("sample_set", ("pop1",)),
                ]
            ),
            ("s1", "s2"),
        ),
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        (
                            "s1",
                            "s2",
                        ),
                    ),
                    ColumnSelection("sample_set", ("pop2",)),
                ]
            ),
            (),
        ),
        (
            tuple(
                [
                    ColumnSelection(
                        "sample",
                        (
                            "s1",
                            "s2",
                            "s4",
                        ),
                    ),
                    ColumnSelection("sample_set", ("pop2",)),
                ]
            ),
            ("s4",),
        ),
    ],
)
def test_track_resolve_columns_delegation(track, sels, expected):
    result = track.resolve_columns(sels)
    assert result == expected


def test_all_set_is_identity(track):
    sel = ColumnSelection("sample_set", ("ALL",))
    assert track.resolve_columns((sel,)) == tuple(track.columns)


@pytest.mark.parametrize("name", ["depth", "depth_sum", "depth_missing_cutoff=3"])
def test_identity_selects_everything(full_ds, name):
    track = full_ds.tracks[name]
    sel = ColumnSelection(IDENTITY_DIM, (config.DEFAULT_GROUPING_SET,))
    assert track.resolve_columns((sel,)) == tuple(track.columns)


@pytest.mark.parametrize(
    "sets,expected",
    [(["pop1"], 3), (["pop1", "pop3"], 5), (["ALL"], 7), (None, 7)],
)
def test_n_selected_by_sample_sets(track, coord, sets, expected):
    assert track.n_selected(coord.with_sample_sets(sets).column) == expected


def test_n_selected_unknown_set_raises(track, coord):
    with pytest.raises(ValueError, match="unknown sample_set labels"):
        track.n_selected(coord.with_sample_sets(["pop0"]).column)


def test_n_selected_intersects_dims(track, coord):
    both = coord.with_samples(["s1", "s2"])
    assert track.n_selected(both.with_sample_sets(["pop2"]).column) == 0
    assert track.n_selected(both.with_sample_sets(["pop1"]).column) == 2


def test_groups(track, coord):
    assert track.groups() == ("ALL", "pop1", "pop2", "pop3")
    pop2 = coord.with_sample_sets(["pop2"]).column
    assert track.groups("sample_set", pop2) == ("ALL", "pop2")


def test_groups_without_sets_fall_back_to_identity(raw_ds):
    assert raw_ds.tracks["depth"].groups() == ("ALL",)


def test_matching_group(track, coord):
    assert track.matching_group(()) == "ALL"
    assert track.matching_group(coord.with_sample_sets(["pop2"]).column) == "pop2"
    assert track.matching_group(coord.with_samples(["s4", "s5"]).column) == "pop2"
    assert track.matching_group(coord.with_samples(["s1"]).column) is None


def test_overlapping_sets_on_track(make_datastore, sample_sets):
    ss = sample_sets.copy(deep=True)
    ss[0, 1] = True  # s1 in pop1 and pop2
    track = make_datastore(sample_sets=ss).tracks["depth"]
    sel = (ColumnSelection("sample_set", ("pop2",)),)
    assert track.resolve_columns(sel) == ("s1", "s4", "s5")
    assert track.groups("sample_set", sel) == ("ALL", "pop1", "pop2")


def test_n_selected_unknown_samples_raise(track, coord):
    with pytest.raises(ValueError, match="unknown sample labels"):
        track.n_selected(coord.with_samples(["s1", "s8"]).column)


def test_n_selected_empty_selection(track, coord):
    assert track.n_selected(coord.with_samples(()).column) == 0


def test_missing_grouping_raises_for_projection(raw_ds):
    track = raw_ds.tracks["depth"]
    coord = Coordinates()
    assert track.n_selected(coord.with_sample_sets(["ALL"]).column) == 7
    with pytest.raises(ValueError, match="no 'sample_set' grouping"):
        track.n_selected(coord.with_sample_sets(["pop1"]).column)


def test_selection_not_applicable_to_track_is_skipped(full_ds):
    summary = full_ds.tracks["depth_sum"]  # column dim sample_set
    sel = (ColumnSelection("sample", ("s1",)),)
    assert summary.resolve_columns(sel) == tuple(summary.columns)


def test_resolve_columns_projection_pair_needs_grouping():
    sel = (ColumnSelection("sample_set", ("pop1",)),)
    with pytest.raises(ValueError, match="no 'sample_set' grouping"):
        resolve_columns(sel, "sample", ["s1", "s2"], {})
    other = (ColumnSelection("tissue", ("x",)),)  # not a projection pair
    assert resolve_columns(other, "sample", ["s1"], {}) == ("s1",)


def test_group_counts(track, coord):
    assert track.group_counts() == {
        "ALL": (7, 7),
        "pop1": (3, 3),
        "pop2": (2, 2),
        "pop3": (2, 2),
    }
    sel = coord.with_sample_sets(["pop1"]).column
    assert track.group_counts("sample_set", sel) == {
        "ALL": (3, 7),
        "pop1": (3, 3),
        "pop2": (0, 2),
        "pop3": (0, 2),
    }


def test_group_counts_without_sets(raw_ds):
    assert raw_ds.tracks["depth"].group_counts() == {"ALL": (7, 7)}


def test_group_counts_overlapping(make_datastore, sample_sets):
    ss = sample_sets.copy(deep=True)
    ss[0, 1] = True  # s1 in pop1 and pop2
    track = make_datastore(sample_sets=ss).tracks["depth"]
    sel = (ColumnSelection("sample_set", ("pop2",)),)  # selects s1, s4, s5
    counts = track.group_counts("sample_set", sel)
    assert counts["ALL"] == (3, 7)
    assert counts["pop1"] == (1, 3)
    assert counts["pop2"] == (3, 3)


def test_sum_hist(track):
    assert track.sum_hist("ALL", 7).sum() == 24  # one count per position


def test_sum_hist_matches_bincount(track):
    sums = track.summaries.sum.column("ALL").values
    assert np.array_equal(track.sum_hist("ALL", 7), np.bincount(sums))


def test_sum_hist_clips_at_the_cap(track, monkeypatch):
    sums = track.summaries.sum.column("ALL").values
    monkeypatch.setattr(config, "MAX_COVERAGE_PER_SAMPLE", 1)
    cap = 2  # n_samples * MAX_COVERAGE_PER_SAMPLE
    assert sums.max() > cap  # the data does exceed the cap
    hist = track.sum_hist("ALL", 2)
    assert len(hist) == cap + 1
    assert hist.sum() == len(sums)
    assert hist[cap] == (sums >= cap).sum()
    assert np.array_equal(hist[:cap], np.bincount(sums)[:cap])


@pytest.mark.parametrize("max_positions", [0, 24, 100])
def test_sum_hist_is_exact_unless_there_are_more_positions(track, max_positions):
    sums = track.summaries.sum.column("ALL").values
    assert np.array_equal(track.sum_hist("ALL", 7, max_positions), np.bincount(sums))


def test_sum_hist_counts_every_kth_position(track):
    sums = track.summaries.sum.column("ALL").values  # 24 positions
    hist = track.sum_hist("ALL", 7, 5)  # every 5th: 0, 5, 10, 15, 20
    assert hist.sum() == 5
    assert np.array_equal(hist, np.bincount(sums[::5]))
    hist = track.sum_hist("ALL", 7, 23)  # every 2nd: 12 positions
    assert np.array_equal(hist, np.bincount(sums[::2]))


SETS = ("ALL", "pop1", "pop2", "pop3")
SIZES = (7, 3, 2, 2)


@pytest.mark.parametrize(("max_positions", "stride"), [(0, 1), (5, 5), (23, 2)])
def test_sum_hists_equal_the_histograms_of_each_set(track, max_positions, stride):
    hists = track.sum_hists(SETS, SIZES, max_positions)
    assert list(hists) == list(SETS)
    for s, n in zip(SETS, SIZES):
        sums = track.summaries.sum.column(s).values
        assert np.array_equal(hists[s], np.bincount(sums[::stride]))
        assert np.array_equal(hists[s], track.sum_hist(s, n, max_positions))


def test_sum_hists_read_the_data_once(track, monkeypatch):
    calls = []
    real = dask.compute

    def counting(*args, **kwargs):
        calls.append(len(args))
        return real(*args, **kwargs)

    monkeypatch.setattr(dask, "compute", counting)
    track.sum_hists(SETS, SIZES)
    assert calls == [len(SETS)]  # one compute for all sets
    track.sum_hists(SETS, SIZES)
    assert calls == [len(SETS)]  # and cached


def test_sum_hists_clip_each_set_at_its_own_cap(track, monkeypatch):
    monkeypatch.setattr(config, "MAX_COVERAGE_PER_SAMPLE", 1)
    hists = track.sum_hists(SETS, SIZES)
    for s, cap in zip(SETS, SIZES):
        sums = track.summaries.sum.column(s).values
        assert len(hists[s]) <= cap + 1
        assert hists[s][-1] == (sums >= len(hists[s]) - 1).sum()
        assert hists[s].sum() == len(sums)


def test_sum_hists_need_one_size_per_set(track):
    with pytest.raises(ValueError, match="same length"):
        track.sum_hists(SETS, SIZES[:2])


def test_sum_hist_requires_summary(raw_ds):
    with pytest.raises(ValueError, match="no sum summary"):
        raw_ds.tracks["depth"].sum_hist("ALL", 7)


def test_column(full_ds):
    column = full_ds.tracks["depth_sum"].column("pop1")
    assert column.dims == ("position",)
    assert column.shape == (24,)


def test_track_is_frozen(d1):
    t = Track("test_track", d1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.name = "other"
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.summaries = Summaries()


def test_track_hashes_by_identity(d1):
    a, b = Track("t", d1), Track("t", d1)
    assert a == a
    assert hash(a) == hash(a)
    assert a != b  # eq=False: instances key lru_cache individually


def test_track_defaults_to_no_summaries(d1):
    summaries = Track("t", d1).summaries
    assert summaries.sum is None
    assert not summaries.missingness


def test_track_validates_groupings_on_construction(d1):
    bad = xr.DataArray(
        np.ones((3, 1), dtype=bool),
        dims=("tissue", "g"),
        coords={"tissue": ["s1", "s2", "s3"], "g": ["x"]},
    )
    with pytest.raises(ValueError, match="grouping dims"):
        Track("t", d1, stored=(bad,))


def test_resolved_selection_is_a_hashable_value(track, coord, genome):
    a = coord.with_sample_sets(["pop1"]).resolve_for(track, genome)
    b = coord.with_sample_sets(["pop1"]).resolve_for(track, genome)
    assert a == b
    assert hash(a) == hash(b)
    assert a != coord.with_sample_sets(["pop2"]).resolve_for(track, genome)


def test_coverage_hist_summary_and_raw_paths(track, coord, genome):
    raw = _helpers.tiny_datatree()["depth"]["values"].values  # (position, sample)
    bins = np.arange(0, 201)

    def expected(columns):
        return np.bincount(np.minimum(raw[:, columns].sum(1), 200), minlength=201)

    # pop2 = s4, s5 matches a group, so the precomputed summary is used
    pop2 = coord.with_sample_sets(["pop2"]).resolve_for(track, genome)
    assert track._matching_group_of(pop2.labels, "sample_set") == "pop2"
    np.testing.assert_array_equal(
        track.coverage_hist(bins=bins, resolved=pop2)[0], expected([3, 4])
    )
    # s4, s5, s6 matches no group, so the raw data is summed
    odd = coord.with_samples(["s4", "s5", "s6"]).resolve_for(track, genome)
    assert track._matching_group_of(odd.labels, "sample_set") is None
    np.testing.assert_array_equal(
        track.coverage_hist(bins=bins, resolved=odd)[0], expected([3, 4, 5])
    )


def _raw_sums(columns):
    raw = _helpers.tiny_datatree()["depth"]["values"].values  # (position, sample)
    return raw[:, columns].sum(1)


def _counting_computes(monkeypatch):
    calls = []
    real = dask.compute
    monkeypatch.setattr(
        dask, "compute", lambda *a, **k: calls.append(len(a)) or real(*a, **k)
    )
    return calls


def test_contig_means_of_every_set(track):
    offsets = track.summaries.sum.coords["offsets"].values
    for s in ("ALL", "pop1", "pop2", "pop3"):
        sums = track.summaries.sum.column(s).values
        expected = [
            sums[a:b].mean() for a, b in zip(offsets[:-1], offsets[1:], strict=True)
        ]
        np.testing.assert_allclose(track.contig_mean_coverage(s), expected)


def test_coverage_hists_of_all_sets_are_read_once(track, coord, genome, monkeypatch):
    calls = _counting_computes(monkeypatch)
    bins = np.arange(0, 201)
    for s in ("ALL", "pop1", "pop2", "pop3"):
        resolved = coord.with_sample_sets([s]).resolve_for(track, genome)
        track.coverage_hist(bins=bins, resolved=resolved)
    assert calls == [4]


@pytest.mark.parametrize("max_bin", [5, 50, 200])
def test_coverage_hist_folds_the_bins_from_the_cached_histogram(
    track, coord, genome, max_bin
):
    resolved = coord.with_sample_sets(["ALL"]).resolve_for(track, genome)
    counts, bins = track.coverage_hist(bins=np.arange(max_bin + 1), resolved=resolved)
    expected = np.bincount(
        np.minimum(_raw_sums(slice(None)), max_bin), minlength=max_bin + 1
    )
    np.testing.assert_array_equal(counts, expected)


def test_coverage_hist_beyond_the_cap_is_still_exact(track, coord, genome, monkeypatch):
    monkeypatch.setattr(config, "MAX_COVERAGE_PER_SAMPLE", 1)  # cap 7 for ALL
    resolved = coord.with_sample_sets(["ALL"]).resolve_for(track, genome)
    counts, _ = track.coverage_hist(bins=np.arange(201), resolved=resolved)
    expected = np.bincount(np.minimum(_raw_sums(slice(None)), 200), minlength=201)
    np.testing.assert_array_equal(counts, expected)


@pytest.mark.parametrize(
    ("columns", "select"),
    [
        (slice(None), lambda c: c.with_sample_sets(["ALL"])),
        ([3, 4], lambda c: c.with_sample_sets(["pop2"])),  # a group: the summary
        ([3, 4, 5], lambda c: c.with_samples(["s4", "s5", "s6"])),  # no group: raw
    ],
)
def test_coverage_hist_estimates_are_scaled_to_the_selection(
    track, coord, genome, columns, select
):
    sums = _raw_sums(columns)
    resolved = select(coord).resolve_for(track, genome)
    counts, _ = track.coverage_hist(
        bins=np.arange(201), resolved=resolved, max_positions=5
    )
    sample = np.bincount(np.minimum(sums[::5], 200), minlength=201)
    np.testing.assert_array_equal(counts, np.rint(sample * 24 / 5).astype(int))
    assert abs(counts.sum() - 24) <= 5


def test_coverage_hist_estimates_use_the_selected_positions(track, coord, genome):
    resolved = (
        coord.with_contigs(["chr2"])
        .with_sample_sets(["ALL"])
        .resolve_for(track, genome)
    )
    ((start, end),) = resolved.intervals.intervals
    n = end - start
    assert 0 < n < 24
    counts, _ = track.coverage_hist(
        bins=np.arange(201), resolved=resolved, max_positions=3
    )
    stride = -(-n // 3)
    sample = np.bincount(
        np.minimum(_raw_sums(slice(None))[start:end][::stride], 200), minlength=201
    )
    m = len(range(0, n, stride))
    np.testing.assert_array_equal(counts, np.rint(sample * n / m).astype(int))


def test_missingness_hists_of_all_sets_are_read_once(track, coord, genome, monkeypatch):
    calls = _counting_computes(monkeypatch)
    for s in ("ALL", "pop1", "pop2", "pop3"):
        resolved = coord.with_sample_sets([s]).resolve_for(track, genome)
        counts, bins = track.missingness_hist(resolved=resolved, missing_cutoff=3)
        assert len(counts) == len(bins) == len(resolved.labels) + 1
    assert calls == [4]


def test_missingness_hist_estimates_are_scaled(track, coord, genome):
    resolved = coord.with_sample_sets(["pop1"]).resolve_for(track, genome)
    exact, _ = track.missingness_hist(resolved=resolved, missing_cutoff=3)
    est, _ = track.missingness_hist(
        resolved=resolved, missing_cutoff=3, max_positions=5
    )
    raw = _helpers.tiny_datatree()["depth"]["values"].values[:, :3]
    missing = (raw <= 3).sum(1)
    sample = np.bincount(missing[::5], minlength=4)
    np.testing.assert_array_equal(est, np.rint(sample * 24 / 5).astype(int))
    assert exact.sum() == 24


PARTIAL = ["s1", "s4", "s5", "s6"]  # raw: ALL, pop1 (s1), pop3 (s6); pop2 is a set


def _partial_selections(track, coord, genome):
    partial = coord.with_samples(PARTIAL)
    return {
        s: partial.with_sample_sets([s]).resolve_for(track, genome)
        for s in ("ALL", "pop1", "pop2", "pop3")
    }


@pytest.mark.parametrize("max_positions", [0, 5])
def test_coverage_hist_many_equals_the_single_calls(
    track, coord, genome, max_positions
):
    selections = _partial_selections(track, coord, genome)
    assert [
        track._matching_group_of(r.labels, "sample_set") for r in selections.values()
    ] == [None, None, "pop2", None]
    bins = {s: np.arange(201) for s in selections}
    many = track.coverage_hist_many(selections, bins, max_positions)
    assert list(many) == list(selections)
    for s, resolved in selections.items():
        counts, b = track.coverage_hist(bins[s], resolved, max_positions)
        np.testing.assert_array_equal(many[s][0], counts)
        np.testing.assert_array_equal(many[s][1], b)


@pytest.mark.parametrize("max_positions", [0, 5])
def test_missingness_hist_many_equals_the_single_calls(
    track, coord, genome, max_positions
):
    selections = _partial_selections(track, coord, genome)
    many = track.missingness_hist_many(selections, 3, max_positions)
    for s, resolved in selections.items():
        counts, b = track.missingness_hist(resolved, 3, max_positions)
        np.testing.assert_array_equal(many[s][0], counts)
        np.testing.assert_array_equal(many[s][1], b)


def test_raw_selections_are_read_in_one_pass(track, coord, genome, monkeypatch):
    selections = _partial_selections(track, coord, genome)
    bins = {s: np.arange(201) for s in selections}
    calls = _counting_computes(monkeypatch)
    track.coverage_hist_many(selections, bins)
    # four summary sets; three raw selections, each with coverage and
    # one missingness histogram per cutoff
    raw_graphs = 3 * (1 + len(track.summaries.missingness))
    assert sorted(calls) == sorted([4, raw_graphs])


def test_coverage_and_missingness_share_the_raw_pass(track, coord, genome, monkeypatch):
    selections = _partial_selections(track, coord, genome)
    bins = {s: np.arange(201) for s in selections}
    calls = _counting_computes(monkeypatch)
    track.coverage_hist_many(selections, bins)
    del calls[:]
    track.missingness_hist_many(selections, 3)
    assert calls == [4]  # only pop2, a sample set: its summary, no raw data


def test_missingness_first_leaves_nothing_for_coverage(
    track, coord, genome, monkeypatch
):
    selections = _partial_selections(track, coord, genome)
    bins = {s: np.arange(201) for s in selections}
    calls = _counting_computes(monkeypatch)
    track.missingness_hist_many(selections, 3)
    del calls[:]
    track.coverage_hist_many(selections, bins)
    assert calls == [4]  # pop2 from the sum summary


def test_raw_bins_beyond_the_selection_cap_need_no_second_pass(
    track, coord, genome, monkeypatch
):
    """The page bins come from whole sets; a selection has fewer samples."""
    monkeypatch.setattr(config, "MAX_COVERAGE_PER_SAMPLE", 1)  # cap 7: 7 columns
    selections = _partial_selections(track, coord, genome)  # ALL: 4 columns
    bins = {s: np.arange(7) for s in selections}  # max bin 6: above 4, within 7
    calls = _counting_computes(monkeypatch)
    again = []  # a second pass over the raw data goes through _raw_graph
    real = type(track)._raw_graph
    monkeypatch.setattr(
        type(track), "_raw_graph", lambda *a, **k: again.append(1) or real(*a, **k)
    )
    cov = track.coverage_hist_many(selections, bins)
    assert again == []
    assert 3 * (1 + len(track.summaries.missingness)) in calls  # the one bundle
    raw = _helpers.tiny_datatree()["depth"]["values"].values
    sums = raw[:, [0, 3, 4, 5]].sum(1)
    np.testing.assert_array_equal(
        cov["ALL"][0], np.bincount(np.minimum(sums, 6), minlength=7)
    )


def test_bundled_raw_hists_equal_independent_numpy(track, coord, genome):
    selections = _partial_selections(track, coord, genome)
    raw = _helpers.tiny_datatree()["depth"]["values"].values  # (position, sample)
    columns = {
        "ALL": [0, 3, 4, 5],
        "pop1": [0],
        "pop3": [5],
    }
    cov = track.coverage_hist_many(selections, {s: np.arange(201) for s in selections})
    mis = track.missingness_hist_many(selections, 3)
    for s, cols in columns.items():
        sums = raw[:, cols].sum(1)
        np.testing.assert_array_equal(
            cov[s][0], np.bincount(np.minimum(sums, 200), minlength=201)
        )
        missing = (raw[:, cols] <= 3).sum(1)
        np.testing.assert_array_equal(
            mis[s][0], np.bincount(missing, minlength=len(cols) + 1)
        )


def test_raw_coverage_beyond_the_cap_is_still_exact(track, coord, genome, monkeypatch):
    monkeypatch.setattr(config, "MAX_COVERAGE_PER_SAMPLE", 1)  # cap = columns
    selections = _partial_selections(track, coord, genome)
    raw = _helpers.tiny_datatree()["depth"]["values"].values
    cov = track.coverage_hist_many(selections, {s: np.arange(201) for s in selections})
    sums = raw[:, [0, 3, 4, 5]].sum(1)
    np.testing.assert_array_equal(
        cov["ALL"][0], np.bincount(np.minimum(sums, 200), minlength=201)
    )


def test_require_missingness(full_ds):
    track = full_ds.tracks["depth"]
    assert track.require_missingness(3) is full_ds.tracks["depth_missing_cutoff=3"]
    with pytest.raises(MissingSummaryError, match=r"cutoff 7 \(available: \[3\]\)"):
        track.require_missingness(7)


def test_group_membership(full_ds):
    membership = full_ds.tracks["depth"].group_membership()
    assert membership["s1"] == ("pop1",)
    assert membership["s4"] == ("pop2",)
    assert membership["s7"] == ("pop3",)


def test_group_membership_without_groups_is_all(raw_ds):
    membership = raw_ds.tracks["depth"].group_membership()
    assert set(membership.values()) == {("ALL",)}


def test_group_membership_lists_every_set(make_datastore, sample_sets):
    ss = sample_sets.copy(deep=True)
    ss[0, 1] = True  # s1 in pop1 and pop2
    track = make_datastore(sample_sets=ss).tracks["depth"]
    assert track.group_membership()["s1"] == ("pop1", "pop2")


def _window_matrix(columns, size):
    raw = _helpers.tiny_datatree()["depth"]["values"].values[:, columns]
    starts = [0, 4, 10, 14, 18]
    return np.array([raw[s : s + size].mean(axis=0) for s in starts])


def test_track_pca_equals_numpy(track, coord, genome):
    resolved = coord.resolve_for(track, genome)
    result = track.pca(resolved, 4)  # windows 0, 4, 10, 14, 18
    windows = _window_matrix(slice(None), 4)
    scaled = windows / windows.mean(axis=0)
    scaled = scaled - scaled.mean(axis=0)
    _, singular, vt = np.linalg.svd(scaled, full_matrices=False)
    np.testing.assert_allclose(
        result.eigenvalues[: len(singular)], singular**2 / 4, rtol=1e-8, atol=1e-12
    )
    np.testing.assert_allclose(
        np.abs(result.components[:, :4]), np.abs(vt.T[:, :4]), atol=1e-8
    )
    assert result.samples == tuple(track.columns)
    assert result.n_windows == 5


def test_track_pca_follows_the_contig_and_sample_selection(track, coord, genome):
    selection = coord.with_contigs(["chr1", "chr10"]).with_samples(["s1", "s4", "s6"])
    result = track.pca(selection.resolve_for(track, genome), 3)  # 0, 3, 6, 18, 21
    assert result.samples == ("s1", "s4", "s6")
    assert result.n_windows == 5
    raw = _helpers.tiny_datatree()["depth"]["values"].values[:, [0, 3, 5]]
    windows = np.array([raw[s : s + 3].mean(axis=0) for s in (0, 3, 6, 18, 21)])
    np.testing.assert_allclose(result.mean_coverage, windows.mean(axis=0))


def test_track_pca_is_cached(track, coord, genome, monkeypatch):
    calls = _counting_computes(monkeypatch)
    resolved = coord.resolve_for(track, genome)
    first = track.pca(resolved, 4)
    assert track.pca(resolved, 4) is first
    assert len(calls) == 1
    assert track.pca(resolved, 3) is not first


def test_track_pca_errors(track, coord, genome):
    resolved = coord.resolve_for(track, genome)
    with pytest.raises(ValueError, match="at least two windows"):
        track.pca(resolved, 11)  # no contig is that long
    with pytest.raises(ValueError, match="at least 1"):
        track.pca(resolved, 0)
    one = coord.with_samples(["s1"]).resolve_for(track, genome)
    with pytest.raises(ValueError, match="at least two samples"):
        track.pca(one, 4)


SEPARATE = np.r_[0:10, 18:24]  # chr1 and chr10, with chr2 between them


def test_histograms_of_contigs_that_are_not_adjacent(track, coord, genome):
    """The summary path and the raw path take positions from two intervals."""
    selection = coord.with_contigs(["chr1", "chr10"])
    assert len(selection.resolve_for(track, genome).intervals.intervals) == 2
    bins = np.arange(201)
    # all samples: the summary of the sample set ALL
    resolved = selection.resolve_for(track, genome)
    assert track._matching_group_of(resolved.labels, "sample_set") == "ALL"
    counts, _ = track.coverage_hist(bins, resolved)
    sums = _raw_sums(slice(None))[SEPARATE]
    np.testing.assert_array_equal(
        counts, np.bincount(np.minimum(sums, 200), minlength=201)
    )
    raw = _helpers.tiny_datatree()["depth"]["values"].values
    missing = (raw[SEPARATE] <= 3).sum(1)
    counts, _ = track.missingness_hist(resolved, missing_cutoff=3)
    np.testing.assert_array_equal(counts, np.bincount(missing, minlength=8))
    # some samples: the raw values
    resolved = selection.with_samples(["s1", "s4", "s5", "s6"]).resolve_for(
        track, genome
    )
    assert track._matching_group_of(resolved.labels, "sample_set") is None
    counts, _ = track.coverage_hist(bins, resolved)
    sums = _raw_sums([0, 3, 4, 5])[SEPARATE]
    np.testing.assert_array_equal(
        counts, np.bincount(np.minimum(sums, 200), minlength=201)
    )
    counts, _ = track.missingness_hist(resolved, missing_cutoff=3)
    missing = (raw[SEPARATE][:, [0, 3, 4, 5]] <= 3).sum(1)
    np.testing.assert_array_equal(counts, np.bincount(missing, minlength=5))


def test_sum_hists_of_contigs_that_are_not_adjacent(track, coord, genome):
    resolved = coord.with_contigs(["chr1", "chr10"]).resolve_for(track, genome)
    hists = track.sum_hists(("ALL",), (7,), 0, resolved.intervals)
    sums = _raw_sums(slice(None))[SEPARATE]
    np.testing.assert_array_equal(hists["ALL"], np.bincount(sums))


def test_the_whole_genome_shares_its_cached_histograms(
    track, coord, genome, monkeypatch
):
    calls = _counting_computes(monkeypatch)
    sets, sizes = ("ALL", "pop1", "pop2", "pop3"), (7, 3, 2, 2)
    track.sum_hists(sets, sizes)  # as compute_threshold_defaults asks
    assert calls == [4]
    resolved = coord.with_sample_sets(["ALL"]).resolve_for(track, genome)
    assert resolved.intervals.n_positions == 24  # the whole genome
    assert track._intervals_key(resolved.intervals) is None
    counts, _ = track.coverage_hist(np.arange(201), resolved)
    assert calls == [4]  # the histograms of the whole genome were reused
    sums = _raw_sums(slice(None))
    np.testing.assert_array_equal(
        counts, np.bincount(np.minimum(sums, 200), minlength=201)
    )
    subset = coord.with_contigs(["chr2"]).with_sample_sets(["ALL"])
    intervals = subset.resolve_for(track, genome).intervals
    assert track._intervals_key(intervals) is intervals  # a part is its own key
