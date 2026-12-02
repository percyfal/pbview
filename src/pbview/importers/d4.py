import re
from pathlib import Path

import pbzarr

from pbview.logging import cli_logger as logger


def ingest(
    path: Path | str,
    d4: list[Path] | list[str],
    *,
    track: str = "depth",
    workers: int = 1,
    progress: bool = True,
    chunk: int | None = None,
    shard: int | None = None,
    shard_columns: int | None = None,
) -> None:
    """Import d4 files to a pbzarr store.

    The store is created from the headers of the files when `path` does not
    exist; otherwise the track is added to it. The samples are named after the
    files, without `.per-base.d4`.

    The layout of the track is that of pbzarr unless given: `chunk` is the
    positions of an inner chunk (65,536), `shard` the inner chunks of a shard
    along the positions (1,024) and `shard_columns` the columns of a shard
    (16). An inner chunk is always one column wide.
    """
    sources: list[tuple[str, str]] = []
    for fn in d4:
        if not re.search(r"\.d4$", str(fn)):
            raise ValueError(f"Input file {fn} does not have .d4 extension")
        sample = re.sub(r"\.per-base\.d4$|\.d4$", "", Path(fn).name)
        sources.append((str(fn), sample))

    logger.info(
        "Importing %i data sources to track %r of %s", len(sources), track, path
    )
    try:
        report = pbzarr.import_d4(
            path,
            track,
            sources,
            dim="sample",
            threads=workers,
            chunk=chunk,
            shard=shard,
            shard_columns=shard_columns,
            progress=progress,
        )
    except (pbzarr.PbzError, ValueError, FileNotFoundError) as e:
        logger.error("Error importing d4 files: %s", e)
        raise
    logger.info(
        "Imported %d positions: %d chunks written, %d skipped, in %.1f s",
        report["positions"],
        report["chunks_written"],
        report["chunks_skipped"],
        report["wall_seconds"],
    )
