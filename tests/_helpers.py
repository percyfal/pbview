import numpy as np
import pbzarr
import xarray as xr

from pbview import config
from pbview.model.grouping import (
    ensure_all_set,
    grouping_hash,
    identity_grouping,
    write_groupings,
)
from pbview.storage import write_arrays


def make_track_group(
    *,
    values: np.ndarray,
    contigs: np.ndarray,
    offsets: np.ndarray,
    column_dim: str = "sample",
    column_values: np.ndarray = None,
) -> xr.Dataset:
    """A track as a dataset: `values` of (position, column) and the reference"""
    return xr.Dataset(
        data_vars={"values": (("position", column_dim), values.T)},
        coords={
            column_dim: (column_dim, column_values),
            "contig_id": ("contig", contigs),
            "contig_length": ("contig", np.diff(offsets)),
        },
    )


def make_pbzarr_datatree(track_name: str = "depth", **kwargs) -> xr.DataTree:
    """The numbers of a tiny track in memory, as a tree with the track as a node.

    The tests read the raw values from it as `tree["depth"]["values"]`.
    """
    return xr.DataTree.from_dict({track_name: make_track_group(**kwargs)})


def _summary(
    *,
    values: np.ndarray,
    membership: xr.DataArray,
    reduce,
    track_name: str,
    provenance: str,
    **attrs,
) -> xr.DataArray:
    """A per-sample-set summary track reduced over the columns of `values`."""
    _, group_dim = membership.dims
    groups = membership[group_dim].values
    data = np.stack(
        [reduce(values[:, membership.sel({group_dim: g}).values]) for g in groups],
        axis=1,
    ).astype(np.int32)
    return xr.DataArray(
        data,
        dims=("position", group_dim),
        coords={group_dim: groups},
        attrs={
            config.ATTR_PROVENANCE: provenance,
            config.ATTR_COLUMN_DIM: group_dim,
            config.ATTR_SOURCE_TRACK: track_name,
            config.ATTR_SOURCE_GROUPING_HASH: grouping_hash(membership),
            **attrs,
        },
    )


def sum_summary(values, membership, track_name="depth") -> xr.DataArray:
    return _summary(
        values=values,
        membership=membership,
        reduce=lambda x: x.sum(axis=1),
        track_name=track_name,
        provenance=config.SUMMARY_SUM,
    )


def missingness_summary(
    values, membership, missing_cutoff=3, track_name="depth"
) -> xr.DataArray:
    return _summary(
        values=values,
        membership=membership,
        reduce=lambda x: (x <= missing_cutoff).sum(axis=1),
        track_name=track_name,
        provenance=config.SUMMARY_MISSINGNESS,
        **{config.ATTR_MISSING_CUTOFF: missing_cutoff},
    )


def make_store(
    path,
    *,
    sample_sets: xr.DataArray | None = None,
    with_sum: bool = False,
    with_missing: bool = False,
    track_name: str = "depth",
):
    """Write a tiny pbzarr store (format 0.5). Groupings are built in memory.

    Only user-supplied groupings are stored; the identity is derived.
    """
    tree = tiny_datatree(track_name=track_name)
    track = tree[track_name]
    samples = track.coords["sample"].values
    values = track["values"].values  # (position, sample)
    reference = dict(
        zip(
            track.coords["contig_id"].values.tolist(),
            track.coords["contig_length"].values.tolist(),
        )
    )
    pbzarr.create(path, reference=reference)
    depth = xr.DataArray(
        values.astype(np.int32),
        dims=("position", "sample"),
        coords={"sample": samples},
    )
    write_arrays(path, {track_name: depth})
    stored = None if sample_sets is None else ensure_all_set(sample_sets)
    if stored is not None:
        write_groupings(path, [stored])
    source = stored if stored is not None else identity_grouping(samples, "sample")
    if with_sum:
        write_arrays(
            path,
            {f"{track_name}_sum": sum_summary(values, source, track_name)},
        )
    if with_missing:
        name = f"{track_name}_missing_cutoff=3"
        write_arrays(path, {name: missingness_summary(values, source, 3, track_name)})
    return path


def tiny_datatree(track_name: str = "depth", contigs=None) -> xr.DataTree:
    """Create a tiny datatree for testing."""
    values = np.array(
        [
            [0, 5, 5, 5, 5, 4, 4, 4, 4, 4]
            + [0, 7, 7, 7, 7, 7, 7, 7]
            + [0, 12, 11, 11, 11, 12],
            [0, 28, 28, 28, 28, 28, 28, 27, 27, 27]
            + [0, 17, 17, 17, 17, 17, 17, 17]
            + [0, 17, 17, 17, 17, 17],
            [0, 33, 33, 34, 33, 34, 33, 34, 34, 34]
            + [0, 13, 13, 13, 13, 13, 12, 12]
            + [0, 21, 21, 21, 22, 22],
            [0, 29, 30, 30, 30, 30, 30, 31, 31, 31]
            + [0, 25, 25, 25, 25, 25, 25, 25]
            + [0, 26, 26, 26, 26, 26],
            [0, 24, 24, 24, 24, 25, 25, 25, 25, 25]
            + [0, 24, 24, 24, 24, 24, 24, 24]
            + [0, 22, 22, 22, 22, 22],
            [0, 7, 7, 9, 8, 9, 10, 11, 11, 11]
            + [0, 16, 16, 16, 16, 16, 16, 16]
            + [0, 8, 8, 7, 7, 7],
            [0, 21, 21, 21, 21, 21, 21, 21, 21, 21]
            + [0, 33, 32, 33, 34, 34, 34, 34]
            + [0, 21, 21, 23, 23, 23],
        ]
    )
    contigs = (
        np.array(contigs)
        if contigs is not None
        else np.array(["chr1", "chr2", "chr10"])
    )
    offsets = np.array([0, 10, 18, 24])
    samples = np.array(["s1", "s2", "s3", "s4", "s5", "s6", "s7"])
    dt = make_pbzarr_datatree(
        values=values, contigs=contigs, offsets=offsets, column_values=samples
    )
    return dt


def sample_sets() -> xr.DataArray:
    """Create a sample sets DataArray for testing."""
    sample_sets = xr.DataArray(
        np.array(
            [
                [True, False, False],
                [True, False, False],
                [True, False, False],
                [False, True, False],
                [False, True, False],
                [False, False, True],
                [False, False, True],
            ]
        ),
        dims=("sample", "sample_set"),
        coords={
            "sample": ["s1", "s2", "s3", "s4", "s5", "s6", "s7"],
            "sample_set": ["pop1", "pop2", "pop3"],
        },
    )
    return sample_sets


SET_COLUMNS = {
    "ALL": [0, 1, 2, 3, 4, 5, 6],
    "pop1": [0, 1, 2],
    "pop2": [3, 4],
    "pop3": [5, 6],
}


def expected_accessible(missing_cutoff, lower=10, upper=200, max_missing=0):
    """Accessible mask per sample set, computed directly from the tiny test data"""
    raw = tiny_datatree()["depth"]["values"].values  # (position, sample)
    out = {}
    for name, columns in SET_COLUMNS.items():
        sums = raw[:, columns].sum(axis=1)
        missing = (raw[:, columns] <= missing_cutoff).sum(axis=1)
        excluded = (sums < lower) | (sums > upper) | (missing > max_missing)
        out[name] = ~excluded
    return out
