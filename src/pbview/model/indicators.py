"""Indicators of a coverage or missingness histogram.

The numbers that the Coverage and Missingness pages show next to the
thresholds: summary statistics of the histogram, cutoffs suggested from
them, and the size of the genome that the thresholds keep. They are plain
functions of a histogram and the sizes of the genome, so they can be
computed without the app, for the tables, for the command line and for
the threshold report alike.
"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-12-01"

from dataclasses import dataclass

import numpy as np

from .histogram import hist_stats


def _fraction(part: int, whole: int) -> float:
    """`part / whole`, nan for an empty genome (no contigs are selected)."""
    return part / whole if whole else float("nan")


@dataclass(frozen=True)
class CoverageIndicators:
    """Indicators of the histogram of the total coverage of a sample set.

    Attributes:
        lower: lower coverage threshold
        lower_by_sample: `lower` divided by the number of samples
        upper: upper coverage threshold
        upper_by_sample: `upper` divided by the number of samples
        accessible_bp: positions with coverage between the thresholds
        frac_active_genome: `accessible_bp` of the selected genome
        frac_full_genome: `accessible_bp` of the whole genome
        median, mean, std: statistics of the histogram
        mean_60, mean_70, mean_80, mean_90: that fraction of the mean, the
            lower cutoffs suggested from it (the app starts at 60%)
        median_plus_1std, median_plus_2std: the upper cutoffs suggested
            from the median (the app starts at median plus 2 std)
    """

    lower: float
    lower_by_sample: float
    upper: float
    upper_by_sample: float
    accessible_bp: int
    frac_active_genome: float
    frac_full_genome: float
    median: float
    mean: float
    std: float
    mean_60: float
    mean_70: float
    mean_80: float
    mean_90: float
    median_plus_1std: float
    median_plus_2std: float

    def as_row(self) -> dict:
        """The columns of the coverage table, in order."""
        return {
            "lower": self.lower,
            "lower_by_sample": self.lower_by_sample,
            "upper": self.upper,
            "upper_by_sample": self.upper_by_sample,
            "accessible_bp": self.accessible_bp,
            "frac_active_genome": self.frac_active_genome,
            "frac_full_genome": self.frac_full_genome,
            "median": self.median,
            "mean": self.mean,
            "60%": self.mean_60,
            "70%": self.mean_70,
            "80%": self.mean_80,
            "90%": self.mean_90,
            "med + 1std": self.median_plus_1std,
            "med + 2std": self.median_plus_2std,
            "std": self.std,
        }


def coverage_indicators(
    counts: np.ndarray,
    bins: np.ndarray,
    lower: float,
    upper: float,
    n_samples: int,
    *,
    active_size: int,
    genome_size: int,
    by_sample: bool = False,
    scale: float = 1.0,
) -> CoverageIndicators:
    """Indicators of a histogram of the total coverage of a sample set.

    Args:
        counts: number of positions in each bin
        bins: the coverage of each bin; with `by_sample` the coverage per
            sample, that is, the total divided by `n_samples`
        lower, upper: coverage thresholds (totals, whatever `by_sample`)
        n_samples: number of samples in the sample set
        active_size: length of the selected contigs
        genome_size: length of all contigs
        by_sample: whether `bins` are per sample
        scale: factor that takes the counts of a sample of the positions
            to all positions; it only scales `accessible_bp`
    """
    stats = hist_stats(counts, bins)
    n = n_samples if by_sample else 1
    included = (bins >= lower / n) & (bins <= upper / n)
    accessible = int(round(counts[included].sum() * scale))
    return CoverageIndicators(
        lower=lower,
        lower_by_sample=lower / n_samples,
        upper=upper,
        upper_by_sample=upper / n_samples,
        accessible_bp=accessible,
        frac_active_genome=_fraction(accessible, active_size),
        frac_full_genome=_fraction(accessible, genome_size),
        median=stats["median"],
        mean=stats["mean"],
        std=stats["std"],
        mean_60=stats["mean"] * 0.6,
        mean_70=stats["mean"] * 0.7,
        mean_80=stats["mean"] * 0.8,
        mean_90=stats["mean"] * 0.9,
        median_plus_1std=stats["median"] + stats["std"],
        median_plus_2std=stats["median"] + 2 * stats["std"],
    )


@dataclass(frozen=True)
class MissingnessIndicators:
    """Indicators of the histogram of the number of missing samples.

    Attributes:
        max_missing_samples: a site with more missing samples is excluded
        max_missing_samples_by_sample: `max_missing_samples` as a fraction
            of the samples in the sample set
        accessible_bp: positions with at most that many missing samples
        frac_active_genome: `accessible_bp` of the selected genome
        frac_full_genome: `accessible_bp` of the whole genome
    """

    max_missing_samples: int
    max_missing_samples_by_sample: float
    accessible_bp: int
    frac_active_genome: float
    frac_full_genome: float

    def as_row(self) -> dict:
        """The columns of the missingness table, in order."""
        return {
            "max_missing_samples": self.max_missing_samples,
            "max_missing_samples_by_sample": self.max_missing_samples_by_sample,
            "accessible_bp": self.accessible_bp,
            "frac_active_genome": self.frac_active_genome,
            "frac_full_genome": self.frac_full_genome,
        }


def missingness_indicators(
    counts: np.ndarray,
    bins: np.ndarray,
    max_missing_samples: int,
    n_samples: int,
    *,
    active_size: int,
    genome_size: int,
) -> MissingnessIndicators:
    """Indicators of a histogram of the number of missing samples.

    Args:
        counts: number of positions with each number of missing samples
        bins: the number of missing samples of each bin
        max_missing_samples: the threshold
        n_samples: number of samples in the sample set
        active_size: length of the selected contigs
        genome_size: length of all contigs
    """
    accessible = int(counts[bins <= max_missing_samples].sum())
    return MissingnessIndicators(
        max_missing_samples=max_missing_samples,
        max_missing_samples_by_sample=max_missing_samples / n_samples,
        accessible_bp=accessible,
        frac_active_genome=_fraction(accessible, active_size),
        frac_full_genome=_fraction(accessible, genome_size),
    )
