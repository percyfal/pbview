"""Write to a pbzarr store (format 0.5).

A store is one Zarr group with every array directly under the root.
`pbzarr.write` adds arrays and never changes one that exists, which is
what the summary tracks and the groupings need when `pbview preprocess` is
run again. The helpers here drop arrays (and with them what depends on a
dimension) and keep the consolidated metadata of the store in step.
"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-12-02"

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pbzarr
import xarray as xr
import zarr
from zarr.codecs import BloscCodec

from pbview.logging import app_logger as logger

# Layout of the tracks that pbview writes. pbzarr gives a new track the
# layout of an import, with shards of 67,108,864 positions; a task that writes
# one shard of 16 columns of int32 holds 4 GiB. A summary track has few
# columns, but the shards are smaller still.
INNER_CHUNK = 65_536
SHARD_POSITIONS = 16_777_216  # 256 inner chunks
MAX_SHARD_COLUMNS = 16


def layout(n_columns: int, *more: int) -> dict[str, Any]:
    """`encoding` for a new array of `n_columns` columns.

    One column in an inner chunk, as in an import; Blosc zstd level 5 with
    byte shuffle, as in an import; and shards that a write task can hold.
    An array of more dimensions after the position (a mask for several
    missing cutoffs) passes their sizes as `more`; a shard holds all of
    them.
    """
    return {
        "chunks": (INNER_CHUNK, 1, *(1 for _ in more)),
        "shards": (
            SHARD_POSITIONS,
            max(1, min(n_columns, MAX_SHARD_COLUMNS)),
            *(max(1, m) for m in more),
        ),
        "compressors": [BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")],
    }


def array_names(path: str | Path) -> list[str]:
    """Names of the arrays directly under the root of a store."""
    return sorted(zarr.open_group(path, mode="r").array_keys())


def arrays_using(path: str | Path, dim: str) -> list[str]:
    """Arrays that have the dimension `dim`, including its label array."""
    group = zarr.open_group(path, mode="r")
    return sorted(
        name
        for name, array in group.arrays()
        if dim in (array.metadata.dimension_names or ())
    )


def drop_arrays(path: str | Path, names: Iterable[str]) -> list[str]:
    """Remove arrays from a store, and update its consolidated metadata."""
    names = [n for n in names if n in array_names(path)]
    if not names:
        return []
    group = zarr.open_group(path, mode="r+")
    for name in names:
        del group[name]
    zarr.consolidate_metadata(path)
    logger.info("Removed %s from %s", names, path)
    return names


def drop_dimension(path: str | Path, dim: str) -> list[str]:
    """Remove every array that uses `dim`, its label array too."""
    return drop_arrays(path, arrays_using(path, dim))


def write_arrays(
    path: str | Path,
    variables: Mapping[str, xr.DataArray],
    *,
    replace: bool = False,
    encoding: Mapping[str, Mapping[str, Any]] | None = None,
) -> xr.Dataset:
    """Add arrays to a store with `pbzarr.write`; return the store reopened.

    Without `replace`, a name that the store already has raises `ValueError`.
    With it, the old array is removed first.
    """
    if replace:
        drop_arrays(path, variables)
    variables = {
        name: _align_to_shards(array, (encoding or {}).get(name, {}).get("shards"))
        for name, array in variables.items()
    }
    return pbzarr.write(path, variables, encoding=encoding)


def _align_to_shards(array: xr.DataArray, shards) -> xr.DataArray:
    """Chunk a lazy array in whole shards.

    A shard is written by one task, so Dask chunks must not split one. The
    chunks of the computation are smaller than a shard (a mask stacked from
    sample sets has chunks of one set); this merges them just before the
    write. The arrays written here are small next to their source.
    """
    if shards is None or array.chunks is None:
        return array
    return array.chunk(dict(zip(array.dims, shards)))
