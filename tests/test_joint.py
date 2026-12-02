import _helpers
import numpy as np
import pytest
import xarray as xr

from pbview import config
from pbview.mask.generate import generate_mask
from pbview.model import joint
from pbview.model.coordinates import Coordinates
from pbview.model.joint import (
    JointHist,
    combined_indicators,
    count_keys,
    joint_from_counts,
    merge_counts,
)
from pbview.model.thresholds import SampleSetThresholds, ThresholdProfile

RAW = _helpers.tiny_datatree()["depth"]["values"].values  # (position, sample)
COLUMNS = _helpers.SET_COLUMNS  # sample set -> columns
SETS = ["ALL", "pop1", "pop2", "pop3"]


def expected(columns, cutoff, lower, upper, max_missing, positions=slice(None)):
    """Number of positions that mask generation keeps, by numpy on the raw data"""
    values = RAW[positions][:, columns]
    sums = values.sum(axis=1)
    missing = (values <= cutoff).sum(axis=1)
    return int(((sums >= lower) & (sums <= upper) & (missing <= max_missing)).sum())


# --- the counting ------------------------------------------------------


@pytest.mark.parametrize("dense_limit", [4_000_000, 1])
def test_count_keys(monkeypatch, dense_limit):
    monkeypatch.setattr(joint, "DENSE_LIMIT", dense_limit)  # bincount or unique
    keys, counts = count_keys(np.array([5, 2, 5, 9, 2, 5]))
    assert keys.tolist() == [2, 5, 9]
    assert counts.tolist() == [2, 3, 1]


def test_count_keys_of_nothing():
    keys, counts = count_keys(np.array([], dtype=int))
    assert len(keys) == len(counts) == 0


def test_merge_counts_adds_the_counts_of_equal_keys():
    keys, counts = merge_counts(
        [
            (np.array([1, 4]), np.array([2, 3])),
            (np.empty(0, dtype=int), np.empty(0, dtype=int)),
            (np.array([4, 7]), np.array([10, 1])),
        ]
    )
    assert keys.tolist() == [1, 4, 7]
    assert counts.tolist() == [2, 13, 1]


def test_joint_hist_from_counts_and_marginals():
    # keys of width 4 (3 samples): coverage * 4 + missing
    keys = np.array([0 * 4 + 3, 5 * 4 + 0, 5 * 4 + 1, 9 * 4 + 0])
    counts = np.array([2, 3, 1, 4])
    j = joint_from_counts(keys, counts, cap=9, n_samples=3, n_positions=10)
    assert j.coverage.tolist() == [0, 5, 5, 9]
    assert j.missing.tolist() == [3, 0, 1, 0]
    assert j.n_counted == 10
    assert j.scale == 1
    assert j.coverage_hist().tolist() == [2, 0, 0, 0, 0, 4, 0, 0, 0, 4]
    assert j.missingness_hist().tolist() == [7, 1, 0, 2]
    assert j.at_cap() == 4


def test_n_within_is_a_rectangle():
    j = JointHist(
        coverage=np.array([1, 1, 5, 5, 9]),
        missing=np.array([0, 2, 0, 2, 0]),
        counts=np.array([1, 2, 4, 8, 16]),
        cap=9,
        n_samples=2,
        n_positions=31,
    )
    assert j.n_within(0, 9, 2) == 31
    assert j.n_within(2, 9, 2) == 28
    assert j.n_within(2, 8, 0) == 4
    assert j.n_within(2, 8, 2) == 12
    assert j.n_within(6, 8, 2) == 0


def test_combined_indicators_scales_a_sample():
    j = JointHist(
        coverage=np.array([5, 5]),
        missing=np.array([0, 1]),
        counts=np.array([3, 1]),
        cap=100,
        n_samples=2,
        n_positions=40,  # 4 counted: every position stands for ten
    )
    c = combined_indicators(j, 1, 10, 0, active_size=20, genome_size=40)
    assert c.accessible_bp == 30
    assert c.frac_active_genome == 1.5  # a sample may overshoot a small selection
    assert c.frac_full_genome == 0.75
    assert not c.upper_reaches_cap


def test_combined_indicators_flags_an_upper_threshold_at_the_cap():
    j = JointHist(
        coverage=np.array([5, 10]),
        missing=np.array([0, 0]),
        counts=np.array([3, 1]),
        cap=10,
        n_samples=1,
        n_positions=4,
    )
    assert combined_indicators(
        j, 0, 10, 0, active_size=4, genome_size=4
    ).upper_reaches_cap
    assert not combined_indicators(
        j, 0, 9, 0, active_size=4, genome_size=4
    ).upper_reaches_cap


def test_combined_indicators_of_an_empty_genome_are_nan():
    j = JointHist(*(np.empty(0, dtype=int),) * 3, cap=10, n_samples=1, n_positions=0)
    c = combined_indicators(j, 0, 10, 0, active_size=0, genome_size=0)
    assert c.accessible_bp == 0
    assert np.isnan(c.frac_active_genome)


# --- the track ---------------------------------------------------------


@pytest.fixture
def track(two_cutoff_store):
    from pbview.model.datastore import DataStore

    return DataStore(two_cutoff_store).tracks["depth"]


@pytest.fixture
def genome(track):
    from pbview.model.coordinates import Genome

    return Genome(
        contigs=track.data["contig_id"].values.tolist(),
        offsets=track.offsets,
    )


def _selections(track, genome, coord=None, sets=SETS):
    coord = coord or Coordinates()
    return {s: coord.with_sample_sets([s]).resolve_for(track, genome) for s in sets}


THRESHOLDS = [(0, 1000, 7), (10, 200, 0), (10, 100, 2), (60, 120, 1), (150, 160, 3)]


@pytest.mark.parametrize("cutoff", [3, 5])
@pytest.mark.parametrize("lower,upper,max_missing", THRESHOLDS)
def test_joint_counts_match_numpy_for_every_set(
    track, genome, cutoff, lower, upper, max_missing
):
    joints = track.joint_hist_many(_selections(track, genome), cutoff)
    for s in SETS:
        got = combined_indicators(
            joints[s], lower, upper, max_missing, active_size=24, genome_size=24
        ).accessible_bp
        assert got == expected(COLUMNS[s], cutoff, lower, upper, max_missing)


def test_the_marginals_are_the_coverage_and_missingness_histograms(track, genome):
    joints = track.joint_hist_many(_selections(track, genome), 3)
    for s in SETS:
        n = len(COLUMNS[s])
        cap = min(n * config.MAX_COVERAGE_PER_SAMPLE, config.MAX_COVERAGE_BIN)
        coverage = track.sum_hist(s, n)
        marginal = joints[s].coverage_hist()
        n_bins = min(len(marginal), len(coverage))
        np.testing.assert_array_equal(marginal[:n_bins], coverage[:n_bins])
        assert joints[s].cap == cap
        counts, _ = track.missingness_hist(
            _selections(track, genome, sets=[s])[s], missing_cutoff=3
        )
        np.testing.assert_array_equal(joints[s].missingness_hist(), counts)


def test_selection_of_contigs(track, genome):
    coord = Coordinates().with_contigs(["chr2"])
    joints = track.joint_hist_many(_selections(track, genome, coord), 3)
    for s in SETS:
        got = combined_indicators(
            joints[s], 10, 150, 1, active_size=8, genome_size=24
        ).accessible_bp
        assert got == expected(COLUMNS[s], 3, 10, 150, 1, slice(10, 18))


def test_a_selection_of_samples_is_counted_from_the_raw_values(track, genome):
    resolved = Coordinates().with_samples(["s1", "s4", "s7"]).resolve_for(track, genome)
    j = track.joint_hist_many({"mine": resolved}, 3)["mine"]
    for lower, upper, max_missing in THRESHOLDS:
        got = combined_indicators(
            j, lower, upper, max_missing, active_size=24, genome_size=24
        ).accessible_bp
        assert got == expected([0, 3, 6], 3, lower, upper, max_missing)


def test_sets_and_other_selections_can_be_asked_for_together(track, genome):
    selections = _selections(track, genome, sets=["pop1"])
    selections["mine"] = (
        Coordinates().with_samples(["s1", "s4"]).resolve_for(track, genome)
    )
    joints = track.joint_hist_many(selections, 3)
    assert list(joints) == ["pop1", "mine"]
    assert joints["pop1"].n_samples == 3
    assert joints["mine"].n_samples == 2


def test_a_cutoff_without_a_summary_is_counted_from_the_raw_values(track, genome):
    joints = track.joint_hist_many(_selections(track, genome), 7)
    for s in SETS:
        got = combined_indicators(
            joints[s], 10, 200, 1, active_size=24, genome_size=24
        ).accessible_bp
        assert got == expected(COLUMNS[s], 7, 10, 200, 1)


def test_a_sample_is_scaled_to_the_selected_positions(track, genome):
    joints = track.joint_hist_many(_selections(track, genome), 3, max_positions=5)
    j = joints["ALL"]
    assert j.n_counted == len(range(0, 24, 5))
    assert j.n_positions == 24
    assert j.scale == pytest.approx(24 / j.n_counted)
    everyone = Coordinates().with_samples(list(track.columns))
    raw = track.joint_hist_many(
        {"x": everyone.resolve_for(track, genome)}, 3, max_positions=5
    )["x"]
    # summary and raw path count the same positions
    assert (raw.coverage == j.coverage).all() and (raw.counts == j.counts).all()


def test_joint_hists_are_cached(track, genome, monkeypatch):
    track.joint_hist_many(_selections(track, genome), 3)
    calls = []
    real = joint.count_keys
    monkeypatch.setattr(joint, "count_keys", lambda k: calls.append(1) or real(k))
    track.joint_hist_many(_selections(track, genome), 3)
    assert calls == []


def test_coverage_is_clipped_at_the_cap(track, genome, monkeypatch):
    monkeypatch.setattr(config, "MAX_COVERAGE_PER_SAMPLE", 5)
    joints = track.joint_hist_many(_selections(track, genome, sets=["pop1"]), 3)
    j = joints["pop1"]
    assert j.cap == 15
    assert j.coverage.max() == 15
    assert combined_indicators(
        j, 0, 100, 3, active_size=24, genome_size=24
    ).upper_reaches_cap


def test_the_summaries_are_required_for_a_set(raw_ds):
    track = raw_ds.tracks["depth"]
    resolved = Coordinates().resolve_for(track, raw_ds.genome)
    # without summaries every selection is counted from the raw values
    j = track.joint_hist_many({"ALL": resolved}, 3)["ALL"]
    assert j.n_counted == 24


# --- the same as `mask generate` --------------------------------------


@pytest.mark.parametrize("lower,upper,max_missing", THRESHOLDS)
def test_combined_accessible_bp_equals_the_generated_mask(
    two_cutoff_store, tmp_path, track, genome, lower, upper, max_missing
):
    profile = ThresholdProfile(
        schema_version=config.SCHEMA_VERSION,
        dataset_id="test",
        sample_sets={
            s: SampleSetThresholds(3, lower, upper, max_missing) for s in SETS
        },
    )
    thresholds = tmp_path / "t.yml"
    profile.write(thresholds)
    output = tmp_path / "mask.zarr"
    generate_mask(two_cutoff_store, threshold=thresholds, output=output, progress=False)
    mask = xr.open_zarr(output, consolidated=True)["accessible"]
    joints = track.joint_hist_many(_selections(track, genome), 3)
    for s in SETS:
        got = combined_indicators(
            joints[s], lower, upper, max_missing, active_size=24, genome_size=24
        ).accessible_bp
        assert got == int(mask.sel(sample_set=s).sum())
