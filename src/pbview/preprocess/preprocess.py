from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar

from pbview import config
from pbview.logging import app_logger as logger
from pbview.model.coordinates import Coordinates
from pbview.model.datastore import DataStore
from pbview.model.grouping import IDENTITY_DIM, read_sampleset_info, write_groupings
from pbview.model.histogram import (
    compute_threshold_defaults,
    fold_hist,
    sample_set_hists,
)
from pbview.model.indicators import coverage_indicators
from pbview.model.joint import combined_indicators
from pbview.model.report import report_from_defaults, report_path_for
from pbview.model.thresholds import default_max_missing_samples, profile_from_defaults
from pbview.model.track import Track
from pbview.storage import layout, write_arrays

from .track import compute_track_missingness, compute_track_sum, summary_array


def _source_membership(
    path: Path | str, track: Track, sampleset_info: Path | str | None
) -> xr.DataArray:
    """Grouping that the summaries are computed from.

    A supplied sampleset_info table is written to the store (the other
    groupings stay); otherwise the track's single stored grouping is used,
    falling back to the identity.
    """
    if sampleset_info is not None:
        membership = read_sampleset_info(sampleset_info, track.columns)
        write_groupings(path, [membership])
        return membership
    stored = [g for dim, g in track.groupings.items() if dim != IDENTITY_DIM]
    if len(stored) > 1:
        raise ValueError(
            f"track {track.name!r} has several groupings "
            f"{[g.dims[1] for g in stored]}; "
            "pass --sampleset-info to choose one"
        )
    return stored[0] if stored else track.groupings[IDENTITY_DIM]


def preprocess(
    path: Path | str,
    track: str = "depth",
    progress: bool = True,
    sampleset_info: Path | str | None = None,
    missing_cutoffs: Sequence[int] = (3,),
    preprocess_sum: bool = True,
    preprocess_missingness: bool = True,
) -> None:
    """Preprocess the pbzarr store for faster access.

    Add track_sum and / or track_count tracks for all samplesets.
    """
    show_progress = ProgressBar() if progress else nullcontext()

    ds = DataStore(path=path)
    source = ds.tracks[track]
    membership = _source_membership(path, source, sampleset_info)

    if preprocess_sum:
        ds_sum = compute_track_sum(source, membership)
        logger.info("Writing track sum to pbzarr store at %s", path)
        name = f"{track}_sum"
        with show_progress:
            write_arrays(
                path,
                {name: summary_array(ds_sum, name)},
                replace=True,
                encoding={name: layout(membership.shape[1])},
            )

    if preprocess_missingness:
        for cutoff in sorted({int(c) for c in missing_cutoffs}):
            ds_miss = compute_track_missingness(
                source, membership, missing_cutoff=cutoff
            )
            logger.info(
                "Writing track missingness (cutoff %d) to pbzarr store at %s",
                cutoff,
                path,
            )
            name = f"{track}_missing_cutoff={cutoff}"
            with show_progress:
                write_arrays(
                    path,
                    {name: summary_array(ds_miss, name)},
                    replace=True,
                    encoding={name: layout(membership.shape[1])},
                )


def _combined_table(
    ds: DataStore,
    track: Track,
    defaults: dict,
    rows: list[dict],
    missing_cutoff: int,
    max_positions: int,
    show_progress,
) -> pd.DataFrame:
    """What the default coverage thresholds and the default missingness
    threshold keep together, for every sample set (see `pbview.model.joint`)."""
    coord = Coordinates()
    sets = [r["sample_set"] for r in rows]
    selections = {
        s: coord.with_sample_sets([s]).resolve_for(track, ds.genome) for s in sets
    }
    with show_progress:
        joints = track.joint_hist_many(selections, missing_cutoff, max_positions)
    table = []
    for s in sets:
        n = len(selections[s].labels)
        indicators = combined_indicators(
            joints[s],
            defaults[f"lower_coverage_{s}"],
            defaults[f"upper_coverage_{s}"],
            default_max_missing_samples(n),
            active_size=ds.genome.size,
            genome_size=ds.genome.size,
        )
        table.append(
            {
                "sample_set": s,
                "max_missing_samples": default_max_missing_samples(n),
                **indicators.as_row(),
            }
        )
    return pd.DataFrame(table)


def compute_thresholds(
    path: Path | str,
    track_name: str = "depth",
    progress: bool = True,
    missing_cutoff: int = 3,
    output: Path | str | None = None,
    max_positions: int | None = None,
) -> None:
    """Compute default thresholds for sum data.

    With `output`, also write them as a threshold file for `mask generate`,
    and the report on the state they were computed in next to it (see
    `pbview.model.report`). With more than `max_positions` positions (default
    `config.MAX_POSITIONS`; 0 uses all) the thresholds and the table
    are estimated from evenly spaced positions; `accessible_bp` is then
    scaled up to the genome size.
    """
    if max_positions is None:
        max_positions = config.MAX_POSITIONS
    show_progress = ProgressBar() if progress else nullcontext()
    ds = DataStore(path=path)
    ds.tracks[track_name].require_missingness(missing_cutoff)

    defaults = compute_threshold_defaults(ds, track_name, max_positions=max_positions)

    track = ds.tracks[track_name]
    coord = Coordinates()
    # Loop sample sets and for each sum data calculate histogram using
    # the defaults for maxbins
    rows = []
    with show_progress:
        hists = sample_set_hists(ds, track_name, max_positions)  # cached
        for ss in track.groups("sample_set"):
            # FIXME: Add option to choose by sample stats
            by_sample = False
            resolved = coord.with_sample_sets([ss]).resolve_for(track, ds.genome)
            n_samples = len(resolved.labels)
            maxbins = defaults[f"maxbins_{ss}"]
            bins = np.arange(maxbins + 1)

            hist = hists[ss]
            counts = fold_hist(hist, maxbins + 1)  # as coverage_hist(bins)
            scale = ds.genome.size / hist.sum()  # 1 unless sampled
            indicators = coverage_indicators(
                counts,
                bins,
                defaults[f"lower_coverage_{ss}"],
                defaults[f"upper_coverage_{ss}"],
                n_samples,
                active_size=ds.genome.size,  # all contigs are selected
                genome_size=ds.genome.size,
                by_sample=by_sample,
                scale=scale,
            )
            rows.append({"sample_set": ss, **indicators.as_row()})
        df = pd.DataFrame(rows)

    print(df)
    print(
        _combined_table(
            ds, track, defaults, rows, missing_cutoff, max_positions, show_progress
        )
    )

    if output is not None:
        profile = profile_from_defaults(track, defaults, ds.id, missing_cutoff)
        profile.write(output)
        logger.info("Wrote thresholds to %s", output)
        report = report_from_defaults(
            track,
            ds.genome,
            profile,
            defaults,
            track_name=track_name,
            max_positions=max_positions,
        )
        report.write(report_path_for(output))
        logger.info("Wrote the report to %s", report_path_for(output))
