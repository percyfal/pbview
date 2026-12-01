import numpy as np
import pytest

from pbview.model.indicators import (
    CoverageIndicators,
    MissingnessIndicators,
    coverage_indicators,
    missingness_indicators,
)

# 18 positions: coverage 2, 3, 4, 5, 6 at 2, 4, 6, 4, 2 positions; mean 4,
# median 4 and variance 24 / 18, so std is sqrt(4 / 3)
BINS = np.arange(10)
COUNTS = np.array([0, 0, 2, 4, 6, 4, 2, 0, 0, 0])
STD = np.sqrt(4 / 3)


def indicators(bins=BINS, by_sample=False, scale=1.0, **kw):
    args = dict(lower=3, upper=5, n_samples=2, active_size=100, genome_size=400)
    args.update(kw)
    return coverage_indicators(
        COUNTS,
        bins,
        args["lower"],
        args["upper"],
        args["n_samples"],
        active_size=args["active_size"],
        genome_size=args["genome_size"],
        by_sample=by_sample,
        scale=scale,
    )


def test_coverage_indicators_by_hand():
    ind = indicators()
    assert ind.mean == 4 and ind.median == 4
    assert ind.std == pytest.approx(STD)
    assert (ind.lower, ind.upper) == (3, 5)
    assert (ind.lower_by_sample, ind.upper_by_sample) == (1.5, 2.5)
    assert ind.accessible_bp == 14  # coverage 3, 4 and 5: 4 + 6 + 4 positions
    assert ind.frac_active_genome == pytest.approx(0.14)
    assert ind.frac_full_genome == pytest.approx(14 / 400)


def test_suggested_cutoffs_follow_the_mean_and_the_median():
    ind = indicators()
    assert (ind.mean_60, ind.mean_70, ind.mean_80, ind.mean_90) == pytest.approx(
        (2.4, 2.8, 3.2, 3.6)
    )
    assert ind.median_plus_1std == pytest.approx(4 + STD)
    assert ind.median_plus_2std == pytest.approx(4 + 2 * STD)


def test_the_thresholds_are_totals_also_when_the_bins_are_per_sample():
    per_sample = BINS / 2
    ind = indicators(bins=per_sample, by_sample=True)
    assert ind.accessible_bp == 14  # the same positions as above
    assert (ind.lower, ind.upper) == (3, 5)
    assert ind.mean == 2 and ind.median == 2  # statistics per sample


def test_the_scale_takes_a_sample_of_positions_to_all_positions():
    ind = indicators(scale=2.5)
    assert ind.accessible_bp == 35
    assert ind.mean == 4  # the statistics are those of the sample


def test_the_fractions_are_nan_without_a_genome():
    ind = indicators(active_size=0)
    assert np.isnan(ind.frac_active_genome)
    assert ind.frac_full_genome == pytest.approx(14 / 400)
    assert np.isnan(indicators(genome_size=0).frac_full_genome)


def test_the_coverage_row_has_the_columns_of_the_table():
    row = indicators().as_row()
    assert list(row) == [
        "lower", "lower_by_sample", "upper", "upper_by_sample", "accessible_bp",
        "frac_active_genome", "frac_full_genome", "median", "mean",
        "60%", "70%", "80%", "90%", "med + 1std", "med + 2std", "std",
    ]  # fmt: skip
    assert row["60%"] == indicators().mean_60
    assert row["med + 2std"] == indicators().median_plus_2std
    assert isinstance(indicators(), CoverageIndicators)


def test_missingness_indicators_by_hand():
    # 10 positions with 0, 1, 2, 3 of 3 samples missing: 5, 3, 1, 1
    counts, bins = np.array([5, 3, 1, 1]), np.arange(4)
    ind = missingness_indicators(
        counts, bins, 1, 3, active_size=20, genome_size=40
    )
    assert isinstance(ind, MissingnessIndicators)
    assert ind.max_missing_samples == 1
    assert ind.max_missing_samples_by_sample == pytest.approx(1 / 3)
    assert ind.accessible_bp == 8  # 0 or 1 missing
    assert ind.frac_active_genome == pytest.approx(0.4)
    assert ind.frac_full_genome == pytest.approx(0.2)
    assert list(ind.as_row()) == [
        "max_missing_samples", "max_missing_samples_by_sample", "accessible_bp",
        "frac_active_genome", "frac_full_genome",
    ]  # fmt: skip
    nothing = missingness_indicators(counts, bins, 1, 3, active_size=0, genome_size=40)
    assert np.isnan(nothing.frac_active_genome)
