"""
Groupings of track columns.

A grouping is a boolean (column, group) membership `DataArray`, for example
`(sample, sample_set)`; a column may belong to several groups.

- Every track exposes a derived *identity* grouping `(column_dim, "identity")`
  with the single set `ALL` (`IDENTITY_DIM`, `config.DEFAULT_GROUPING_SET`).
  It is computed from the column labels and never stored. A track whose
  column dim is already `identity` has none.
- Stored groupings are user-supplied only. A grouping is an array directly
  under the root of the store, `<group_dim>_membership` with dims
  `(column_dim, group_dim)`, next to the label array `<group_dim>`. Every
  track that has the column dim has the grouping. They are read with
  `read_groupings` and written with `write_groupings`, always contain an
  all-True `ALL` set (`ensure_all_set`) and cannot use the reserved dim
  `identity`.
- A summary track's column dim is the group dim of the grouping it was
  computed from (`identity` when there is no user grouping), and
  `pbview:source_grouping_hash` (`grouping_hash`) detects staleness.
"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-10-28"

import hashlib
from collections.abc import Iterable, Mapping
from types import MappingProxyType

import numpy as np
import pandas as pd
import xarray as xr

from pbview import config
from pbview.logging import app_logger as logger
from pbview.storage import drop_dimension, write_arrays

GROUPING_NAME = "column_groupings"
IDENTITY_DIM = "identity"
MEMBERSHIP_SUFFIX = "_membership"


def grouping_hash(grouping: xr.DataArray) -> str:
    """Compute a hash for a (column, group) membership DataArray"""
    column_dim, group_dim = grouping.dims
    payload = b"|".join(
        [
            grouping.values.tobytes(),
            *(str(s).encode() for s in grouping[column_dim].values),
            *(str(s).encode() for s in grouping[group_dim].values),
        ]
    )
    return "md5:" + hashlib.md5(payload).hexdigest()


def read_sampleset_info(
    path,
    columns: Iterable[str],
    *,
    column_dim: str = "sample",
    group_dim: str = "sample_set",
) -> xr.DataArray:
    """Read a two-column (sample, sample_set) table as a membership with `ALL` first.

    Rows for labels not in `columns` are ignored; a column listed in no
    set belongs only to `ALL`. A column may be in several sets.
    """
    columns = [str(c) for c in columns]
    df = pd.read_table(
        path, header=None, sep=r"\s+", names=[column_dim, group_dim], dtype=str
    )
    df = df[df[column_dim].isin(columns)]
    sets = grouping_sets_from_dataframe(df, column_dim=column_dim, group_dim=group_dim)
    return ensure_all_set(
        membership_from_sets(columns, sets, column_dim=column_dim, group_dim=group_dim)
    )


def grouping_sets_from_dataframe(
    df: pd.DataFrame,
    *,
    column_dim: str,
    group_dim: str,
) -> Mapping[str, frozenset]:
    """Convert a general grouping DataFrame to a mapping of group names to members.

    Group members in `column_dim` and map them to names in `group_dim`. The
    resulting mapping is immutable and can be used to create a grouping DataArray.

    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame, got {type(df)}")
    if len(set([column_dim, group_dim]).difference(set(df.columns.values))) != 0:
        raise ValueError(
            f"Expected DataFrame containing columns ({column_dim}, "
            f"{group_dim}), got {list(df.columns.values)}"
        )
    sets = {k: frozenset(v[column_dim]) for k, v in df.groupby(group_dim)}
    return MappingProxyType(sets)


def membership_from_sets(
    columns: Iterable[str],
    sets: Mapping[str, Iterable[str]],
    *,
    column_dim: str,
    group_dim: str,
) -> xr.DataArray:
    """Determine membership of columns from sets."""
    columns = tuple(columns)
    members = {name: frozenset(m) for name, m in sets.items()}
    unknown = set().union(*members.values()) - set(columns)
    if unknown:
        raise ValueError(f"Unknown {column_dim} labels in groups: {unknown}")
    data = np.array(
        [[col in members[group] for group in members] for col in columns],
        dtype=bool,
    ).reshape(len(columns), len(members))
    return xr.DataArray(
        data,
        dims=(column_dim, group_dim),
        coords={column_dim: list(columns), group_dim: list(members)},
        name=GROUPING_NAME,
    )


def identity_grouping(
    columns: Iterable[str],
    column_dim: str,
    name: str = config.DEFAULT_GROUPING_SET,
) -> xr.DataArray:
    """Grouping with one set containing every column (derived)"""
    columns = [str(c) for c in columns]
    return membership_from_sets(
        columns, {name: columns}, column_dim=column_dim, group_dim=IDENTITY_DIM
    )


def ensure_all_set(
    membership: xr.DataArray,
    name: str = config.DEFAULT_GROUPING_SET,
) -> xr.DataArray:
    """Return membership with an all-True `name` set, added first. Idempotent."""
    column_dim, group_dim = membership.dims
    if name in membership[group_dim].values.tolist():
        if not bool(membership.sel({group_dim: name}).all()):
            raise ValueError(f"set {name!r} is reserved and must contain every column")
        return membership
    columns = membership[column_dim].values
    all_ = xr.DataArray(
        np.ones((len(columns), 1), dtype=bool),
        dims=membership.dims,
        coords={column_dim: columns, group_dim: [name]},
        name=membership.name,
    )
    return xr.concat([all_, membership], dim=group_dim)


def membership_name(group_dim: str) -> str:
    """Name of the array that holds the grouping of `group_dim`."""
    return f"{group_dim}{MEMBERSHIP_SUFFIX}"


def read_groupings(store: xr.Dataset) -> tuple[xr.DataArray, ...]:
    """The groupings of an opened pbzarr store.

    The boolean arrays `<group_dim>_membership` of two dimensions, the
    column dim first, that have no genomic dimension.
    """
    found = []
    for name, array in store.data_vars.items():
        if array.ndim != 2 or array.dtype != bool:
            continue
        if name == membership_name(array.dims[1]) and array.dims[0] != "position":
            found.append(array.compute())
    return tuple(found)


def write_groupings(path, groupings: Iterable[xr.DataArray]) -> xr.Dataset | None:
    """Write groupings to the root of a store.

    A grouping that the store already has is left alone. One whose group dim
    is in the store with other members is replaced, and with it everything
    that uses the group dim, which is stale: the summary tracks made from the
    old grouping.
    """
    import pbzarr

    groupings = tuple(groupings)
    for g in groupings:
        if g.ndim != 2:
            raise ValueError(f"Grouping must be 2-d, got {g.dims}")
        if g.dims[1] == IDENTITY_DIM:
            raise ValueError(f"group_dim {IDENTITY_DIM!r} is reserved; it is derived")
    store = pbzarr.open(path)
    for grouping in (ensure_all_set(g) for g in groupings):
        group_dim = grouping.dims[1]
        name = membership_name(group_dim)
        grouping = grouping.rename(name)
        stored = {g.dims[1]: g for g in read_groupings(store)}.get(group_dim)
        if stored is not None and grouping_hash(stored) == grouping_hash(grouping):
            continue
        if group_dim in store.dims:  # labels or members change
            dropped = drop_dimension(path, group_dim)
            logger.info("Replacing the grouping %r: removed %s", group_dim, dropped)
        store = write_arrays(path, {name: grouping})
    return store


def validate_grouping(
    grouping: xr.DataArray | None,
    track_column_dim: str,
    track_column_labels: np.ndarray,
    track_dims: Iterable[str],
) -> xr.DataArray | None:
    if grouping is None:
        return None
    if grouping.ndim != 2 or grouping.dims[0] != track_column_dim:
        raise ValueError(
            f"grouping dims must be ({track_column_dim!r}, <group_dim>), "
            f"got {grouping.dims}"
        )
    group_dim = grouping.dims[1]
    if group_dim in set(track_dims):
        raise ValueError(f"group dim {grouping.dims[1]!r} collides with a track dim")
    if group_dim == IDENTITY_DIM:
        raise ValueError(f"group dim {IDENTITY_DIM!r} is reserved; it is derived")
    all_name = config.DEFAULT_GROUPING_SET
    if all_name not in grouping[group_dim].values.tolist() or not bool(
        grouping.sel({group_dim: all_name}).all()
    ):
        raise ValueError(
            f"grouping {group_dim!r} must contain a set {all_name!r} "
            "with all True values"
        )
    if grouping.dtype != bool:
        raise ValueError(f"grouping must be boolean, got {grouping.dtype}")
    if not np.array_equal(grouping[track_column_dim].values, track_column_labels):
        raise ValueError(f"grouping {track_column_dim!r} labels do not match the track")
    return grouping


def validate_track_groupings(
    groupings: Iterable[xr.DataArray] | None,
    track_column_dim: str,
    track_column_labels: np.ndarray,
    track_dims: Iterable[str],
) -> Mapping[str, xr.DataArray]:
    """Validate a list of track groupings.

    A grouping is an xr.DataArray that maps the columns of a track (
    source) to a set of groups (target). The source dimension must
    have the same column dimension as the track, and the target
    dimension must not collide with any of the track dimensions.

    Args:
        groupings: Iterable of xarray DataArrays representing groupings.
        track_column_dim: The name of the column dimension in the track.
        track_dims: Iterable of dimension names (row, column) in the track.

    Returns:
        A dictionary mapping grouping names to validated xarray DataArrays.
    """
    track_dims = tuple(track_dims)
    out = dict[str, xr.DataArray]()
    if groupings is None:
        return MappingProxyType(out)
    for g in groupings:
        g = validate_grouping(g, track_column_dim, track_column_labels, track_dims)
        if g is None:
            continue
        group_dim = g.dims[1]
        if group_dim in out:
            raise ValueError(f"Duplicate group dim {group_dim!r} in groupings")
        out[group_dim] = g
    return MappingProxyType(out)
