from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import pbzarr
import xarray as xr
import zarr
from dask.diagnostics import ProgressBar

from pbview import config
from pbview.logging import cli_logger as logger
from pbview.model.coordinates import Genome
from pbview.model.datastore import DataStore
from pbview.model.thresholds import ThresholdProfile
from pbview.model.track import MissingSummaryError
from pbview.storage import layout, write_arrays


def _stack(arrays: list[xr.DataArray], sample_sets: list[str]) -> xr.DataArray:
    return xr.concat(
        arrays, dim=xr.DataArray(sample_sets, dims="sample_set", name="sample_set")
    )


LAYERS = ("excluded_missing", "excluded_coverage", "accessible")


def _build_mask_dataset(results, thresholds, cutoffs=None):
    """Build a dataset of boolean masks over positions.

    A mask here means a boolean array across positions. The polarity
    of a mask is inferred from the name where
      - `accessible`      : True = site is included
      - `excluded_*` : True = site is discarded based on the named
        criterion

    results: {sample_set: {"excluded_missing": arr, "excluded_coverage": arr,
                           "accessible": arr}}
    cutoffs: with cutoffs, "excluded_missing" and "accessible" are
        instead {missing cutoff: arr} and get a `missing_cutoff` dimension

    """
    sample_sets = list(results)
    ds = {}
    for layer in LAYERS:
        if cutoffs is not None and layer != "excluded_coverage":
            stacked = xr.concat(
                [
                    _stack([results[s][layer][c] for s in sample_sets], sample_sets)
                    for c in cutoffs
                ],
                dim=xr.DataArray(
                    list(cutoffs), dims="missing_cutoff", name="missing_cutoff"
                ),
            ).transpose("position", "sample_set", "missing_cutoff")
        else:
            stacked = _stack([results[s][layer] for s in sample_sets], sample_sets)
            stacked = stacked.transpose("position", "sample_set")
        ds[layer] = stacked.astype(bool)

    attrs = {
        config.ATTR_MASK_SCHEMA_VERSION: config.SCHEMA_VERSION,
        config.ATTR_MASK_THRESHOLDS: thresholds.to_dict(),
    }
    if cutoffs is not None:
        attrs[config.ATTR_MASK_MISSING_CUTOFFS] = list(cutoffs)
    return xr.Dataset(data_vars=ds, coords={"sample_set": sample_sets}, attrs=attrs)


def _save_mask(dataset: xr.Dataset, genome: Genome, output):
    """Write the masks as a pbzarr store (format 0.5) of their own.

    The store has the reference of the data store, one array for each
    layer (dims `(position, sample_set)`, and with several missing
    cutoffs `(position, sample_set, missing_cutoff)` for the layers that
    depend on it), and the thresholds in the attributes of its root. An
    existing output is an error.
    """
    reference = dict(zip(map(str, genome.contigs), map(int, genome.lengths)))
    pbzarr.create(output, reference=reference)
    layers = {name: dataset[name] for name in LAYERS}
    encoding = {
        name: layout(*(dataset[name].sizes[d] for d in dataset[name].dims[1:]))
        for name in LAYERS
    }
    write_arrays(output, layers, encoding=encoding)
    group = zarr.open_group(output, mode="r+")
    group.attrs.update(dataset.attrs)
    zarr.consolidate_metadata(output)


def generate_mask(
    path: Path | str,
    *,
    threshold: Path | str,
    output: Path | str | None = None,
    track_name: str = "depth",
    progress: bool = True,
    missing_cutoffs: Sequence[int] | None = None,
) -> None:
    """Generate accessible sites for the pbzarr store.

    By default each sample set uses the missing-data cutoff in the
    threshold file. With `missing_cutoffs`, masks are generated for each
    of these cutoffs instead, and the layers that depend on the cutoff
    (`excluded_missing`, `accessible`) get a `missing_cutoff` dimension.
    """
    ds = DataStore(path=path)
    logger.info(
        "Creating accessible sites for track %s based on threshold %s",
        track_name,
        threshold,
    )
    logger.info("Writing accessible sites to pbzarr store at %s", output)
    show_progress = ProgressBar() if progress else nullcontext()

    with open(threshold, "r") as f:
        threshold_data = ThresholdProfile.from_yaml(f.read())
    track = ds.tracks[track_name]
    summaries = track.summaries
    if summaries.sum is None:
        raise MissingSummaryError(
            f"track {track_name!r} has no sum summary; run `pbview preprocess`"
        )
    cutoffs = sorted({int(c) for c in missing_cutoffs}) if missing_cutoffs else None

    results = {}
    for ss, thresholds in threshold_data.sample_sets.items():
        # Calculate excluded_coverage mask
        sums = summaries.sum.column(ss)
        excluded_coverage = (sums < thresholds.lower_coverage) | (
            sums > thresholds.upper_coverage
        )

        # Calculate excluded_missing masks, for the cutoff in the threshold
        # file or for each requested cutoff
        keys = cutoffs if cutoffs is not None else [thresholds.missing_cutoff]
        excluded_missing = {}
        accessible = {}
        for key in keys:
            miss = track.require_missingness(key).column(ss)
            excluded_missing[key] = miss > thresholds.max_missing_samples
            # Combine exclusion masks and invert for accessible sites
            accessible[key] = ~(excluded_coverage | excluded_missing[key])

        results[ss] = {
            "excluded_coverage": excluded_coverage,
            "excluded_missing": excluded_missing
            if cutoffs
            else excluded_missing[keys[0]],
            "accessible": accessible if cutoffs else accessible[keys[0]],
        }

    # Write mask to output store
    with show_progress:
        dataset = _build_mask_dataset(results, threshold_data, cutoffs)
        _save_mask(dataset, ds.genome, output)
