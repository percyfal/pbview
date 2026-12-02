"""
Preprocessing track module.

Preprocess pbzarr track for faster access.
"""

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-09-15"

import numpy as np
import xarray as xr

from pbview import config
from pbview.logging import app_logger as logger
from pbview.model.grouping import grouping_hash
from pbview.model.track import Track


def _summarize(
    track: Track,
    membership: xr.DataArray,
    values: xr.DataArray,
    provenance: str,
    **extra_attrs,
) -> xr.Dataset:
    """Sum `values` over the columns of each group in `membership`.

    Returns a dataset of one array `values` with the attributes that tell
    what it is a summary of; `summary_array` takes it to a track to write.
    """
    column_dim, group_dim = membership.dims
    values, member = xr.align(values, membership.astype(np.int32), join="exact")
    data = (
        xr.dot(values, member, dim=column_dim)
        .astype(np.int32)
        .transpose("position", group_dim)
    )
    return xr.Dataset(
        data_vars={"values": data.chunk({group_dim: -1, "position": 1_000_000})},
        coords={group_dim: membership[group_dim].values},
        attrs={
            config.ATTR_PROVENANCE: provenance,
            config.ATTR_COLUMN_DIM: group_dim,
            config.ATTR_SOURCE_TRACK: track.name,
            config.ATTR_SOURCE_GROUPING_HASH: grouping_hash(membership),
            **extra_attrs,
        },
    )


def compute_track_sum(track: Track, membership: xr.DataArray) -> xr.Dataset:
    """Sum a track over the groups of a (column, group) membership.

    Args:
        track: The input track data.
        membership: Boolean membership of the track columns in groups.
    Returns:
        Dataset with `values` of dims (position, group dim), one column per group.
    """
    logger.info("Computing sums for %d groups", membership.shape[1])
    return _summarize(
        track, membership, track.values.astype(np.int32), config.SUMMARY_SUM
    )


def compute_track_missingness(
    track: Track, membership: xr.DataArray, missing_cutoff: int = 3
) -> xr.Dataset:
    """Count missing columns (value <= missing_cutoff) per group and position."""
    logger.info("Computing missingness for %d groups", membership.shape[1])
    return _summarize(
        track,
        membership,
        (track.values <= missing_cutoff).astype(np.int32),
        config.SUMMARY_MISSINGNESS,
        **{config.ATTR_MISSING_CUTOFF: missing_cutoff},
    )


def summary_array(summary: xr.Dataset, name: str) -> xr.DataArray:
    """The array of a summary dataset, named `name`, with its attributes."""
    array = summary["values"].rename(name)
    array.attrs = dict(summary.attrs)
    return array
