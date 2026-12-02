"""Threshold report: the state behind a threshold file.

A threshold file holds what `pbview mask generate` needs, the
thresholds, and nothing else, so it is easy to edit by hand. The
report is a snapshot, written next to it, of the state that the
thresholds were chosen in: the genome and the selection of contigs and
samples, and for each sample set its size, the thresholds, the
statistics of the histograms behind them, the cutoffs that follow from
the statistics and how much of the genome the thresholds keep, alone
and together. These are the numbers on the Coverage, Missingness and
Summary pages (`pbview.model.indicators`, `pbview.model.joint`). The
report is not read back by any command and is not meant to be edited.

"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-12-01"

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from pbview import __version__
from pbview.config import REPORT_SCHEMA_VERSION

from .coordinates import Coordinates, active_genome_size
from .indicators import coverage_indicators, missingness_indicators
from .joint import combined_indicators
from .track import sample_stride

if TYPE_CHECKING:
    from .coordinates import Genome
    from .thresholds import ThresholdProfile
    from .track import Track


def report_path_for(thresholds: str | Path) -> Path:
    """Where the report of a threshold file goes: next to it, as
    `<name>.report.yml` (`thresholds.yml` gives `thresholds.report.yml`)."""
    path = Path(thresholds)
    return path.with_name(f"{path.stem}.report.yml")


ALL_CONTIGS = "all"
ALL_IN_LENGTH_RANGE = "all within the length filter"


def _num(value, digits: int = 3) -> float:
    """A plain float, rounded; yaml cannot write numpy numbers."""
    return round(float(value), digits)


@dataclass(frozen=True)
class Estimate:
    """The histograms are estimates from every `stride`-th position.

    Attributes:
        max_positions: the limit that made the stride larger than 1
        stride: every `stride`-th selected position was counted
    """

    max_positions: int
    stride: int


@dataclass(frozen=True)
class GenomeSummary:
    """The genome and the selection of contigs and samples.

    Attributes:
        size: length of all contigs
        n_contigs: number of contigs
        selected_contigs: number of selected contigs
        selected_size: length of the selected contigs
        min_contig_length: contigs shorter than this are not selected
        max_contig_length: contigs longer than this are not selected, or
            None for no limit
        contigs: "all" or "all within the length filter" when the length
            filter alone makes the selection, otherwise the names of the
            selected contigs
        samples: number of selected samples
        samples_total: number of samples
    """

    size: int
    n_contigs: int
    selected_contigs: int
    selected_size: int
    min_contig_length: int
    max_contig_length: int | None
    contigs: str | list[str]
    samples: int
    samples_total: int


@dataclass(frozen=True)
class SuggestedCutoffs:
    """Cutoffs that follow from the histogram of the total coverage.

    The app starts at `mean_60` and `median_plus_2std`.
    """

    mean_60: float
    mean_70: float
    mean_80: float
    mean_90: float
    median_plus_1std: float
    median_plus_2std: float


@dataclass(frozen=True)
class CoverageSummary:
    """The histogram of the total coverage of a sample set, and what the
    coverage thresholds keep of the genome."""

    mean: float
    median: float
    std: float
    suggested: SuggestedCutoffs
    accessible_bp: int
    frac_active_genome: float
    frac_full_genome: float


@dataclass(frozen=True)
class MissingnessSummary:
    """What the missingness threshold keeps of the genome."""

    accessible_bp: int
    frac_active_genome: float
    frac_full_genome: float


@dataclass(frozen=True)
class CombinedSummary:
    """What the coverage and missingness thresholds keep together: the
    positions that `pbview mask generate` marks accessible.

    `upper_reaches_cap` is true when the upper coverage threshold is at or
    above the coverage at which sums are clipped, which makes the count an
    overestimate (see `pbview.model.joint.CombinedIndicators`).
    """

    accessible_bp: int
    frac_active_genome: float
    frac_full_genome: float
    upper_reaches_cap: bool


@dataclass(frozen=True)
class SampleSetReport:
    """One sample set.

    Attributes:
        sample_size: number of selected samples in the set
        sample_size_total: number of samples in the set
        thresholds: the thresholds of the threshold file and the same
            relative to the number of selected samples
        coverage, missingness, combined: None when no sample of the set is
            selected. `combined` is also None in a report written before it
            existed.
    """

    sample_size: int
    sample_size_total: int
    thresholds: dict[str, float]
    coverage: CoverageSummary | None
    missingness: MissingnessSummary | None
    combined: CombinedSummary | None = None


@dataclass(frozen=True)
class ThresholdReport:
    schema_version: int
    dataset_id: str
    track: str
    pbview_version: str
    created: str
    estimated: Estimate | None
    genome: GenomeSummary
    sample_sets: dict[str, SampleSetReport]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["estimated"] = False if self.estimated is None else data["estimated"]
        return data

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    def write(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml())

    @classmethod
    def from_yaml(cls, text: str) -> ThresholdReport:
        data = yaml.safe_load(text)
        if data.get("schema_version") != REPORT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported report schema version: {data.get('schema_version')}"
            )
        sets = {}
        for name, s in data["sample_sets"].items():
            cov, mis, comb = s["coverage"], s["missingness"], s.get("combined")
            sets[name] = SampleSetReport(
                sample_size=s["sample_size"],
                sample_size_total=s["sample_size_total"],
                thresholds=s["thresholds"],
                coverage=None
                if cov is None
                else CoverageSummary(
                    **{**cov, "suggested": SuggestedCutoffs(**cov["suggested"])}
                ),
                missingness=None if mis is None else MissingnessSummary(**mis),
                combined=None if comb is None else CombinedSummary(**comb),
            )
        estimated = data["estimated"]
        return cls(
            schema_version=data["schema_version"],
            dataset_id=data["dataset_id"],
            track=data["track"],
            pbview_version=data["pbview_version"],
            created=data["created"],
            estimated=Estimate(**estimated) if estimated else None,
            genome=GenomeSummary(**data["genome"]),
            sample_sets=sets,
        )

    @classmethod
    def read(cls, path: str | Path) -> ThresholdReport:
        return cls.from_yaml(Path(path).read_text())


def _genome_summary(
    track: Track,
    genome: Genome,
    coord: Coordinates,
    min_contig_length: int,
    max_contig_length: int | None,
) -> GenomeSummary:
    selected = coord.selected_contigs(genome)
    in_range = genome.contigs_in_length_range(
        min_contig_length, np.inf if max_contig_length is None else max_contig_length
    )
    if set(selected) == set(in_range):
        no_filter = min_contig_length == 0 and max_contig_length is None
        contigs = ALL_CONTIGS if no_filter else ALL_IN_LENGTH_RANGE
    else:
        contigs = [str(c) for c in selected]  # plain strings for yaml
    return GenomeSummary(
        size=int(genome.size),
        n_contigs=len(genome.contigs),
        selected_contigs=len(selected),
        selected_size=active_genome_size(coord, genome),
        min_contig_length=int(min_contig_length),
        max_contig_length=None if max_contig_length is None else int(max_contig_length),
        contigs=contigs,
        samples=len(track.resolve_columns(coord.column)),
        samples_total=len(track.columns),
    )


def build_report(
    track: Track,
    genome: Genome,
    coord: Coordinates,
    profile: ThresholdProfile,
    maxbins: Mapping[str, int],
    *,
    track_name: str,
    min_contig_length: int = 0,
    max_contig_length: int | None = None,
    max_positions: int = 0,
    created: str | None = None,
) -> ThresholdReport:
    """Report on a selection and the thresholds chosen for it.

    The histograms come from `Track.coverage_hist_many` and
    `Track.missingness_hist_many` for the selection `coord`, with the bins
    that the Coverage and Missingness pages use, so they are the pages'
    cached histograms when the pages have shown them; nothing here depends on
    the app. The combined accessibility comes from `Track.joint_hist_many`,
    which needs one more pass over the data unless the Summary page has
    counted it.

    Args:
        track: the track the thresholds are for
        genome: the genome of the data store
        coord: the selected contigs and samples
        profile: the thresholds that are exported
        maxbins: last coverage bin of each sample set
        track_name: name of the track
        min_contig_length, max_contig_length: the contig length filter that
            went into `coord` (recorded, not applied)
        max_positions: limit on the positions counted for the histograms,
            as on the pages; 0 counts all
        created: time stamp, default now (UTC)
    """
    sets = list(profile.sample_sets)
    selections = {
        s: coord.with_sample_sets([s]).resolve_for(track, genome) for s in sets
    }
    sizes = {s: len(selections[s].labels) for s in sets}
    totals = {s: n for s, (_, n) in track.group_counts("sample_set", ()).items()}
    coverage = track.coverage_hist_many(
        selections, {s: np.arange(maxbins[s] + 1) for s in sets}, max_positions
    )
    missingness, combined = {}, {}
    for cutoff in sorted({t.missing_cutoff for t in profile.sample_sets.values()}):
        chosen = {
            s: selections[s]
            for s in sets
            if profile.sample_sets[s].missing_cutoff == cutoff
        }
        missingness.update(track.missingness_hist_many(chosen, cutoff, max_positions))
        combined.update(track.joint_hist_many(chosen, cutoff, max_positions))

    active, full = active_genome_size(coord, genome), int(genome.size)
    reports = {}
    for s in sets:
        t, n = profile.sample_sets[s], sizes[s]
        thresholds = dict(asdict(t))
        cov = mis = comb = None
        if n > 0:
            thresholds["lower_coverage_by_sample"] = _num(t.lower_coverage / n)
            thresholds["upper_coverage_by_sample"] = _num(t.upper_coverage / n)
            thresholds["max_missing_samples_by_sample"] = _num(
                t.max_missing_samples / n, 6
            )
            counts, bins = coverage[s]
            c = coverage_indicators(
                counts,
                bins,
                t.lower_coverage,
                t.upper_coverage,
                n,
                active_size=active,
                genome_size=full,
            )
            cov = CoverageSummary(
                mean=_num(c.mean),
                median=_num(c.median),
                std=_num(c.std),
                suggested=SuggestedCutoffs(
                    mean_60=_num(c.mean_60),
                    mean_70=_num(c.mean_70),
                    mean_80=_num(c.mean_80),
                    mean_90=_num(c.mean_90),
                    median_plus_1std=_num(c.median_plus_1std),
                    median_plus_2std=_num(c.median_plus_2std),
                ),
                accessible_bp=int(c.accessible_bp),
                frac_active_genome=_num(c.frac_active_genome, 6),
                frac_full_genome=_num(c.frac_full_genome, 6),
            )
            counts, bins = missingness[s]
            m = missingness_indicators(
                counts,
                bins,
                t.max_missing_samples,
                n,
                active_size=active,
                genome_size=full,
            )
            mis = MissingnessSummary(
                accessible_bp=int(m.accessible_bp),
                frac_active_genome=_num(m.frac_active_genome, 6),
                frac_full_genome=_num(m.frac_full_genome, 6),
            )
            c = combined_indicators(
                combined[s],
                t.lower_coverage,
                t.upper_coverage,
                t.max_missing_samples,
                active_size=active,
                genome_size=full,
            )
            comb = CombinedSummary(
                accessible_bp=int(c.accessible_bp),
                frac_active_genome=_num(c.frac_active_genome, 6),
                frac_full_genome=_num(c.frac_full_genome, 6),
                upper_reaches_cap=c.upper_reaches_cap,
            )
        reports[s] = SampleSetReport(
            sample_size=n,
            sample_size_total=int(totals[s]),
            thresholds=thresholds,
            coverage=cov,
            missingness=mis,
            combined=comb,
        )
    stride = sample_stride(active, max_positions)
    return ThresholdReport(
        schema_version=REPORT_SCHEMA_VERSION,
        dataset_id=profile.dataset_id,
        track=track_name,
        pbview_version=__version__,
        created=created
        or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        estimated=Estimate(max_positions, stride) if stride > 1 else None,
        genome=_genome_summary(
            track, genome, coord, min_contig_length, max_contig_length
        ),
        sample_sets=reports,
    )


def report_from_state(
    state,
    profile: ThresholdProfile,
    maxbins: Mapping[str, int],
    *,
    max_positions: int = 0,
    created: str | None = None,
) -> ThresholdReport:
    """Report on the selection of a `SelectionState`, as the app shows it."""
    upper = state.upper
    return build_report(
        state.track(),
        state.datastore.genome,
        state.coord,
        profile,
        maxbins,
        track_name=state.active_track,
        min_contig_length=int(state.lower),
        max_contig_length=None if math.isinf(upper) else int(upper),
        max_positions=max_positions,
        created=created,
    )


def report_from_defaults(
    track: Track,
    genome: Genome,
    profile: ThresholdProfile,
    defaults: Mapping[str, int],
    *,
    track_name: str,
    max_positions: int = 0,
    created: str | None = None,
) -> ThresholdReport:
    """Report on the whole genome and all samples, with the default thresholds.

    `defaults` is the output of `compute_threshold_defaults`, and `profile`
    that of `profile_from_defaults`.
    """
    return build_report(
        track,
        genome,
        Coordinates(),
        profile,
        {s: defaults[f"maxbins_{s}"] for s in profile.sample_sets},
        track_name=track_name,
        max_positions=max_positions,
        created=created,
    )
