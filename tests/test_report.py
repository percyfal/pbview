import math
from pathlib import Path

import _helpers
import dask
import numpy as np
import pytest
import yaml

from pbview.config import REPORT_SCHEMA_VERSION
from pbview.model.histogram import compute_threshold_defaults, hist_stats
from pbview.model.report import (
    ALL_CONTIGS,
    ALL_IN_LENGTH_RANGE,
    Estimate,
    ThresholdReport,
    report_from_defaults,
    report_from_state,
    report_path_for,
)
from pbview.model.thresholds import profile_from_defaults, profile_from_state
from pbview.view.datastore import DataStoreView

CREATED = "2026-12-01T12:00:00+00:00"
RAW = _helpers.tiny_datatree()["depth"]["values"].values  # (position, sample)
SETS = ["ALL", "pop1", "pop2", "pop3"]


@pytest.fixture
def defaults(full_ds):
    return compute_threshold_defaults(full_ds, "depth", max_positions=0)


@pytest.fixture
def default_report(full_ds, defaults):
    track = full_ds.tracks["depth"]
    profile = profile_from_defaults(track, defaults, full_ds.id, missing_cutoff=3)
    return report_from_defaults(
        track,
        full_ds.genome,
        profile,
        defaults,
        track_name="depth",
        created=CREATED,
    )


@pytest.fixture
def dsv(full_ds):
    return DataStoreView(full_ds, max_positions=0)


def state_report(dsv, **kw):
    state = dsv.state
    profile = profile_from_state(state, dsv.state.datastore.id)
    maxbins = dsv.pages["Coverage"].maxbins_default
    return report_from_state(state, profile, maxbins, created=CREATED, **kw)


# ---- what is in a report


def test_the_report_names_the_data_and_the_program(default_report, full_ds):
    from pbview import __version__

    r = default_report
    assert r.schema_version == REPORT_SCHEMA_VERSION
    assert r.dataset_id == full_ds.id
    assert r.track == "depth"
    assert r.pbview_version == __version__
    assert r.created == CREATED
    assert r.estimated is None
    assert list(r.sample_sets) == SETS


def test_the_genome_block_of_the_whole_genome(default_report):
    g = default_report.genome
    assert (g.size, g.n_contigs) == (24, 3)
    assert (g.selected_contigs, g.selected_size) == (3, 24)
    assert (g.min_contig_length, g.max_contig_length) == (0, None)
    assert g.contigs == ALL_CONTIGS
    assert (g.samples, g.samples_total) == (7, 7)


def test_the_sample_sets_have_their_sizes_and_thresholds(default_report, defaults):
    sizes = {s: (r.sample_size, r.sample_size_total)
             for s, r in default_report.sample_sets.items()}  # fmt: skip
    assert sizes == {"ALL": (7, 7), "pop1": (3, 3), "pop2": (2, 2), "pop3": (2, 2)}
    t = default_report.sample_sets["pop1"].thresholds
    assert t["missing_cutoff"] == 3
    assert t["lower_coverage"] == defaults["lower_coverage_pop1"]
    assert t["upper_coverage"] == defaults["upper_coverage_pop1"]
    assert t["max_missing_samples"] == 1
    assert t["lower_coverage_by_sample"] == pytest.approx(27 / 3, abs=1e-3)
    assert t["upper_coverage_by_sample"] == pytest.approx(90 / 3, abs=1e-3)
    assert t["max_missing_samples_by_sample"] == pytest.approx(1 / 3, abs=1e-6)


def test_the_statistics_and_the_suggested_cutoffs_equal_numpy(default_report, defaults):
    columns_of = {"ALL": slice(None), "pop1": [0, 1, 2], "pop3": [5, 6]}
    for name, columns in columns_of.items():
        r = default_report.sample_sets[name]
        sums = RAW[:, columns].sum(axis=1)
        maxbin = defaults[f"maxbins_{name}"]
        bins = np.arange(maxbin + 1)
        hist = np.bincount(np.minimum(sums, maxbin), minlength=maxbin + 1)
        stats = hist_stats(hist, bins)
        c = r.coverage
        assert c.mean == pytest.approx(stats["mean"], abs=1e-3)
        assert c.median == stats["median"]
        assert c.std == pytest.approx(stats["std"], abs=1e-3)
        s = c.suggested
        assert s.mean_60 == pytest.approx(0.6 * stats["mean"], abs=1e-3)
        assert s.mean_70 == pytest.approx(0.7 * stats["mean"], abs=1e-3)
        assert s.mean_80 == pytest.approx(0.8 * stats["mean"], abs=1e-3)
        assert s.mean_90 == pytest.approx(0.9 * stats["mean"], abs=1e-3)
        assert s.median_plus_1std == pytest.approx(
            stats["median"] + stats["std"], abs=1e-3
        )
        assert s.median_plus_2std == pytest.approx(
            stats["median"] + 2 * stats["std"], abs=1e-3
        )
        lower = defaults[f"lower_coverage_{name}"]
        upper = defaults[f"upper_coverage_{name}"]
        kept = int(hist[(bins >= lower) & (bins <= upper)].sum())
        assert c.accessible_bp == kept
        assert c.frac_active_genome == pytest.approx(kept / 24, abs=1e-6)
        assert c.frac_full_genome == pytest.approx(kept / 24, abs=1e-6)


def test_the_missingness_block_equals_numpy(default_report):
    for name, columns, max_missing in (
        ("ALL", slice(None), 3), ("pop1", [0, 1, 2], 1), ("pop2", [3, 4], 1),
    ):  # fmt: skip
        m = default_report.sample_sets[name].missingness
        missing = (RAW[:, columns] <= 3).sum(axis=1)
        kept = int((missing <= max_missing).sum())
        assert m.accessible_bp == kept
        assert m.frac_full_genome == pytest.approx(kept / 24, abs=1e-6)


def test_the_combined_block_equals_numpy(default_report):
    thresholds = default_report.sample_sets
    for name, columns in (("ALL", slice(None)), ("pop1", [0, 1, 2]), ("pop3", [5, 6])):
        t = thresholds[name].thresholds
        values = RAW[:, columns]
        sums = values.sum(axis=1)
        missing = (values <= t["missing_cutoff"]).sum(axis=1)
        kept = int(
            (
                (sums >= t["lower_coverage"])
                & (sums <= t["upper_coverage"])
                & (missing <= t["max_missing_samples"])
            ).sum()
        )
        c = thresholds[name].combined
        assert c.accessible_bp == kept
        assert c.frac_full_genome == pytest.approx(kept / 24, abs=1e-6)
        # together they keep no more than either criterion alone
        assert kept <= thresholds[name].coverage.accessible_bp
        assert kept <= thresholds[name].missingness.accessible_bp


def test_a_report_without_the_combined_block_can_be_read(default_report):
    data = yaml.safe_load(default_report.to_yaml())
    for s in data["sample_sets"].values():
        del s["combined"]
    old = ThresholdReport.from_yaml(yaml.safe_dump(data, sort_keys=False))
    assert all(s.combined is None for s in old.sample_sets.values())


@pytest.mark.parametrize(
    ("thresholds", "report"),
    [
        ("thresholds.yml", "thresholds.report.yml"),
        ("out/my.thresholds.yaml", "out/my.thresholds.report.yml"),
        ("t", "t.report.yml"),
    ],
)
def test_the_report_goes_next_to_the_thresholds(thresholds, report):
    assert report_path_for(thresholds) == Path(report)


def test_the_defaults_report_reuses_the_coverage_pass_of_the_defaults(
    full_ds, monkeypatch
):
    defaults = compute_threshold_defaults(full_ds, "depth", max_positions=0)
    track = full_ds.tracks["depth"]
    profile = profile_from_defaults(track, defaults, full_ds.id, missing_cutoff=3)
    calls = []
    real = dask.compute
    monkeypatch.setattr(
        dask, "compute", lambda *a, **k: calls.append(len(a)) or real(*a, **k)
    )
    report_from_defaults(track, full_ds.genome, profile, defaults, track_name="depth")
    # the missingness and the combined accessibility of the four sample sets,
    # one pass each; the coverage of the whole genome was cached by
    # compute_threshold_defaults
    assert calls == [4, 4]


# ---- the selection of the app


def test_a_subset_of_contigs_is_recorded_with_their_names(dsv):
    dsv.state.contigs = ["chr1", "chr10"]
    g = state_report(dsv).genome
    assert (g.selected_contigs, g.selected_size, g.size) == (2, 16, 24)
    assert g.contigs == ["chr1", "chr10"]  # no length filter gives this selection


def test_the_length_filter_alone_is_not_a_list_of_contigs(dsv):
    dsv.state.lower = 8  # chr1 (10) and chr2 (8), not chr10 (6)
    g = state_report(dsv).genome
    assert (g.selected_contigs, g.selected_size) == (2, 18)
    assert g.contigs == ALL_IN_LENGTH_RANGE
    assert (g.min_contig_length, g.max_contig_length) == (8, None)
    dsv.state.upper = 9
    g = state_report(dsv).genome
    assert (g.min_contig_length, g.max_contig_length) == (8, 9)
    assert g.contigs == ALL_IN_LENGTH_RANGE and g.selected_contigs == 1


def test_a_pick_inside_the_length_filter_is_a_list(dsv):
    dsv.state.lower = 8
    dsv.state.contigs = ["chr2"]
    g = state_report(dsv).genome
    assert g.contigs == ["chr2"] and g.min_contig_length == 8


def test_selected_samples_are_counted(dsv):
    dsv.state.samples = ["s1", "s4", "s5", "s6"]
    r = state_report(dsv)
    assert (r.genome.samples, r.genome.samples_total) == (4, 7)
    sizes = {s: (x.sample_size, x.sample_size_total) for s, x in r.sample_sets.items()}
    assert sizes == {"ALL": (4, 7), "pop1": (1, 3), "pop2": (2, 2), "pop3": (1, 2)}
    thresholds = r.sample_sets["pop1"].thresholds
    assert thresholds["lower_coverage_by_sample"] == pytest.approx(
        dsv.state.lower_coverage_pop1 / 1, abs=1e-3
    )


def test_a_set_without_selected_samples_has_no_statistics(dsv):
    dsv.state.samples = ["s1", "s2", "s3"]  # all of pop1, none of pop2 and pop3
    r = state_report(dsv)
    assert r.sample_sets["pop1"].coverage is not None
    for name in ("pop2", "pop3"):
        s = r.sample_sets[name]
        assert (s.sample_size, s.coverage, s.missingness, s.combined) == (
            0, None, None, None,
        )  # fmt: skip
        assert "lower_coverage_by_sample" not in s.thresholds
    assert ThresholdReport.from_yaml(r.to_yaml()) == r


def test_the_report_equals_the_tables_of_the_pages(dsv):
    dsv.state.contigs = ["chr1", "chr10"]
    dsv.state.upper_coverage_pop1 = 70  # a threshold that is not the default
    r = state_report(dsv)
    cov = dsv.pages["Coverage"].table._df_rx().set_index("sample_set")
    mis = dsv.pages["Missingness"].table._df_rx().set_index("sample_set")
    approx = lambda x, digits=1e-3: pytest.approx(x, abs=digits)  # noqa: E731
    for s in SETS:
        c, m = r.sample_sets[s].coverage, r.sample_sets[s].missingness
        row = cov.loc[s]
        suggested = c.suggested
        assert c.mean == approx(row["mean"])
        assert c.median == row["median"]
        assert c.std == approx(row["std"])
        assert suggested.mean_60 == approx(row["60%"])
        assert suggested.mean_70 == approx(row["70%"])
        assert suggested.mean_80 == approx(row["80%"])
        assert suggested.mean_90 == approx(row["90%"])
        assert suggested.median_plus_1std == approx(row["med + 1std"])
        assert suggested.median_plus_2std == approx(row["med + 2std"])
        assert c.accessible_bp == row["accessible_bp"]
        assert c.frac_active_genome == approx(row["frac_active_genome"], 1e-6)
        assert c.frac_full_genome == approx(row["frac_full_genome"], 1e-6)
        assert r.sample_sets[s].thresholds["upper_coverage"] == row["upper"]
        row = mis.loc[s]
        assert m.accessible_bp == row["accessible_bp"]
        assert m.frac_active_genome == approx(row["frac_active_genome"], 1e-6)
        assert m.frac_full_genome == approx(row["frac_full_genome"], 1e-6)
    pop1 = r.sample_sets["pop1"].thresholds
    assert pop1["upper_coverage"] == 70


def test_the_fractions_differ_for_a_subset_of_contigs(dsv):
    dsv.state.contigs = ["chr2"]
    c = state_report(dsv).sample_sets["ALL"].coverage
    assert c.frac_active_genome == pytest.approx(c.accessible_bp / 8, abs=1e-6)
    assert c.frac_full_genome == pytest.approx(c.accessible_bp / 24, abs=1e-6)
    assert c.frac_active_genome > c.frac_full_genome


# ---- estimates


def test_exact_histograms_say_nothing_about_estimates(default_report):
    assert default_report.estimated is None
    assert default_report.to_dict()["estimated"] is False


def test_sampled_histograms_are_marked_as_estimates(dsv):
    assert state_report(dsv, max_positions=5).estimated == Estimate(5, 5)
    dsv.state.contigs = ["chr1"]  # 10 positions
    assert state_report(dsv, max_positions=4).estimated == Estimate(4, 3)
    assert state_report(dsv, max_positions=10).estimated is None
    assert state_report(dsv, max_positions=0).estimated is None


# ---- the file


def test_the_yaml_has_the_documented_layout(default_report):
    data = yaml.safe_load(default_report.to_yaml())
    assert list(data) == [
        "schema_version", "dataset_id", "track", "pbview_version", "created",
        "estimated", "genome", "sample_sets",
    ]  # fmt: skip
    assert list(data["sample_sets"]["ALL"]) == [
        "sample_size", "sample_size_total", "thresholds", "coverage", "missingness",
        "combined",
    ]  # fmt: skip
    assert list(data["sample_sets"]["ALL"]["combined"]) == [
        "accessible_bp", "frac_active_genome", "frac_full_genome",
        "upper_reaches_cap",
    ]  # fmt: skip
    assert list(data["sample_sets"]["ALL"]["coverage"]) == [
        "mean", "median", "std", "suggested", "accessible_bp",
        "frac_active_genome", "frac_full_genome",
    ]  # fmt: skip
    assert list(data["sample_sets"]["ALL"]["coverage"]["suggested"]) == [
        "mean_60", "mean_70", "mean_80", "mean_90",
        "median_plus_1std", "median_plus_2std",
    ]  # fmt: skip
    assert data["genome"]["contigs"] == "all"


def test_the_report_round_trips(default_report, tmp_path):
    assert ThresholdReport.from_yaml(default_report.to_yaml()) == default_report
    path = tmp_path / "thresholds.report.yml"
    default_report.write(path)
    assert ThresholdReport.read(path) == default_report


def test_the_report_with_a_selection_and_estimates_round_trips(dsv):
    dsv.state.contigs = ["chr1", "chr10"]
    dsv.state.samples = ["s1", "s4", "s5", "s6"]
    report = state_report(dsv, max_positions=5)
    assert report.estimated is not None and isinstance(report.genome.contigs, list)
    assert ThresholdReport.from_yaml(report.to_yaml()) == report


def test_another_schema_version_is_refused(default_report):
    data = default_report.to_dict()
    data["schema_version"] = REPORT_SCHEMA_VERSION + 1
    with pytest.raises(ValueError, match="Unsupported report schema version"):
        ThresholdReport.from_yaml(yaml.safe_dump(data))


def test_the_time_stamp_is_utc_now_unless_given(full_ds, defaults):
    track = full_ds.tracks["depth"]
    profile = profile_from_defaults(track, defaults, full_ds.id, missing_cutoff=3)
    report = report_from_defaults(
        track, full_ds.genome, profile, defaults, track_name="depth"
    )
    from datetime import datetime, timedelta, timezone

    created = datetime.fromisoformat(report.created)
    assert created.utcoffset() == timedelta(0)
    assert abs(datetime.now(timezone.utc) - created) < timedelta(minutes=1)


def test_nothing_in_the_yaml_is_a_numpy_number(default_report):
    # yaml.safe_dump raises for numpy scalars; to_yaml worked, and so does this
    def walk(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from walk(v)
        elif isinstance(value, list):
            for v in value:
                yield from walk(v)
        else:
            yield value

    for value in walk(default_report.to_dict()):
        assert type(value).__module__ == "builtins" or value is None, value
    assert not math.isnan(default_report.sample_sets["ALL"].coverage.mean)
