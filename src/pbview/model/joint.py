"""Joint histogram of coverage and missingness, and the combined accessibility.

`pbview mask generate` keeps a position of a sample set when its total
coverage is between the lower and upper threshold *and* at most
`max_missing_samples` of its samples are missing. The Coverage and
Missingness pages show what each criterion keeps alone. What both keep
together needs the two numbers of every position at once, but not the
positions themselves: the number of positions for each pair (coverage,
number of missing samples) is enough. One pass over the data counts the
pairs, and every choice of thresholds is then a sum over a rectangle of
that table, so moving a threshold reads nothing.

The table is kept sparse (only pairs that occur), because dense it has
`cap x (n_samples + 1)` entries, which is large for many samples.
"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-12-02"

from dataclasses import dataclass

import dask
import dask.array as da
import numpy as np

# Largest key for which a chunk is counted with bincount; above it with
# np.unique, which does not allocate a count for every possible key.
DENSE_LIMIT = 4_000_000
# Partial counts that are merged at a time
MERGE_FANIN = 8


def _fraction(part: float, whole: int) -> float:
    return part / whole if whole else float("nan")


@dataclass(frozen=True)
class JointHist:
    """Number of positions for each pair of coverage and missing samples.

    The pairs that occur, sorted by coverage, then missing. Coverage is the
    total of the sample set, clipped at `cap` (the last coverage is `cap`
    and means `cap` or more, as in the coverage histograms).

    Attributes:
        coverage, missing, counts: parallel arrays, one entry for each pair
        cap: coverage at which sums are clipped
        n_samples: number of samples in the set (missing is 0 to this)
        n_positions: positions in the selection; with `counts.sum()` less
            than this the counts are those of a sample of the positions
    """

    coverage: np.ndarray
    missing: np.ndarray
    counts: np.ndarray
    cap: int
    n_samples: int
    n_positions: int

    @property
    def n_counted(self) -> int:
        return int(self.counts.sum())

    @property
    def scale(self) -> float:
        """Factor that takes counts of a sample of the positions to all of them."""
        counted = self.n_counted
        return self.n_positions / counted if counted else 1.0

    def n_within(self, lower: float, upper: float, max_missing: int) -> int:
        """Counted positions with `lower <= coverage <= upper` and at most
        `max_missing` missing samples."""
        keep = (
            (self.coverage >= lower)
            & (self.coverage <= upper)
            & (self.missing <= max_missing)
        )
        return int(self.counts[keep].sum())

    def at_cap(self) -> int:
        """Counted positions in the last coverage bin, `cap` or more."""
        return int(self.counts[self.coverage >= self.cap].sum())

    def coverage_hist(self) -> np.ndarray:
        """Histogram of coverage, summed over the missing samples."""
        return np.bincount(self.coverage, weights=self.counts, minlength=1).astype(
            np.int64
        )

    def missingness_hist(self) -> np.ndarray:
        """Histogram of the number of missing samples."""
        return np.bincount(
            self.missing, weights=self.counts, minlength=self.n_samples + 1
        ).astype(np.int64)


def count_keys(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct values of non-negative integers `key` and how often each occurs."""
    key = np.asarray(key).ravel()
    if key.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if int(key.max()) < DENSE_LIMIT:
        counts = np.bincount(key)
        present = np.flatnonzero(counts)
        return present.astype(np.int64), counts[present].astype(np.int64)
    values, counts = np.unique(key, return_counts=True)
    return values.astype(np.int64), counts.astype(np.int64)


def merge_counts(parts) -> tuple[np.ndarray, np.ndarray]:
    """Add up the (values, counts) of several `count_keys`."""
    parts = [p for p in parts if len(p[0])]
    if not parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(parts) == 1:
        return parts[0]
    values = np.concatenate([p[0] for p in parts])
    counts = np.concatenate([p[1] for p in parts])
    unique, inverse = np.unique(values, return_inverse=True)
    total = np.bincount(inverse, weights=counts, minlength=len(unique))
    return unique, total.astype(np.int64)


def key_of(coverage: da.Array, missing: da.Array, cap: int, n_samples: int) -> da.Array:
    """One number for each position that encodes (coverage, missing)."""
    clipped = da.minimum(coverage, cap).astype(np.int64)
    return clipped * (n_samples + 1) + missing.astype(np.int64)


def counts_graph(key: da.Array):
    """Lazy (values, counts) of the distinct keys of a 1-d dask array.

    Each chunk is counted by its own task, and the partial counts are merged
    in a tree, so that no more than `MERGE_FANIN` of them are held at once.
    """
    parts = [
        dask.delayed(count_keys)(block) for block in key.to_delayed().ravel().tolist()
    ]
    if not parts:
        return dask.delayed(merge_counts)([])
    while len(parts) > 1:
        parts = [
            dask.delayed(merge_counts)(parts[i : i + MERGE_FANIN])
            for i in range(0, len(parts), MERGE_FANIN)
        ]
    return parts[0]


def joint_from_counts(
    keys: np.ndarray, counts: np.ndarray, cap: int, n_samples: int, n_positions: int
) -> JointHist:
    """`JointHist` from the counts of `key_of` keys."""
    width = n_samples + 1
    return JointHist(
        coverage=(keys // width).astype(np.int64),
        missing=(keys % width).astype(np.int64),
        counts=np.asarray(counts, dtype=np.int64),
        cap=int(cap),
        n_samples=int(n_samples),
        n_positions=int(n_positions),
    )


@dataclass(frozen=True)
class CombinedIndicators:
    """What the coverage and the missingness thresholds keep together.

    Attributes:
        accessible_bp: positions with coverage between the thresholds and
            at most `max_missing_samples` missing samples; this is the
            count of `pbview mask generate`
        frac_active_genome: `accessible_bp` of the selected genome
        frac_full_genome: `accessible_bp` of the whole genome
        upper_reaches_cap: the upper coverage threshold is at or above the
            coverage at which sums were clipped, so positions of more
            coverage than the threshold are counted as accessible. Raise
            `PBVIEW_MAX_COVERAGE_PER_SAMPLE` for an exact count.
    """

    accessible_bp: int
    frac_active_genome: float
    frac_full_genome: float
    upper_reaches_cap: bool

    def as_row(self) -> dict:
        """The columns of the combined table, in order."""
        return {
            "accessible_bp": self.accessible_bp,
            "frac_active_genome": self.frac_active_genome,
            "frac_full_genome": self.frac_full_genome,
            "upper_reaches_cap": self.upper_reaches_cap,
        }


def combined_indicators(
    joint: JointHist,
    lower: float,
    upper: float,
    max_missing_samples: int,
    *,
    active_size: int,
    genome_size: int,
) -> CombinedIndicators:
    """Positions kept by the coverage and the missingness thresholds together.

    Args:
        joint: counts of a sample set
        lower, upper: coverage thresholds (totals)
        max_missing_samples: a site with more missing samples is excluded
        active_size: length of the selected contigs
        genome_size: length of all contigs
    """
    accessible = int(
        round(joint.n_within(lower, upper, max_missing_samples) * joint.scale)
    )
    return CombinedIndicators(
        accessible_bp=accessible,
        frac_active_genome=_fraction(accessible, active_size),
        frac_full_genome=_fraction(accessible, genome_size),
        upper_reaches_cap=bool(upper >= joint.cap and joint.at_cap() > 0),
    )
