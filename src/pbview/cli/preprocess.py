from pathlib import Path

import click

from pbview.logging import log_level
from pbview.model.report import report_path_for
from pbview.preprocess import preprocess as preprocess_mod

from ._common import (
    max_positions_option,
    memory_limit_option,
    missing_data_threshold_option,
    missing_summary_errors,
    path_argument,
    progress_option,
    sampleset_info_option,
    set_threads,
    threads_option,
    track_name_option,
    workers_option,
)


@click.group()
def preprocess() -> None:
    """Preprocess the Zarr store for faster access"""
    pass


@click.command("all")
@path_argument(exists=True, dir_okay=True, nargs=1)
@workers_option(default=1)
@threads_option(default=1)
@track_name_option()
@log_level()
@progress_option()
@sampleset_info_option()
@missing_data_threshold_option(multiple=True, default=(3,))
@set_threads
def preprocess_all(
    path: Path | str,
    track_name: str,
    progress: bool,
    missing_data_threshold: tuple[int, ...],
    sampleset_info: str | None = None,
) -> None:
    """Aggregate sum and missingness data."""
    preprocess_mod.preprocess(
        path,
        track=track_name,
        progress=progress,
        sampleset_info=sampleset_info,
        missing_cutoffs=missing_data_threshold,
    )


@click.command("sum")
@path_argument(exists=True, dir_okay=True, nargs=1)
@workers_option(default=1)
@threads_option(default=1)
@track_name_option()
@log_level()
@progress_option()
@sampleset_info_option()
@set_threads
def preprocess_sum(
    path: Path | str,
    track_name: str,
    progress: bool,
    sampleset_info: str | None = None,
) -> None:
    """Aggregate coverage sum data."""
    preprocess_mod.preprocess(
        path,
        track=track_name,
        progress=progress,
        sampleset_info=sampleset_info,
        preprocess_missingness=False,
    )


@click.command("missingness")
@path_argument(exists=True, dir_okay=True, nargs=1)
@workers_option(default=1)
@threads_option(default=1)
@track_name_option()
@log_level()
@progress_option()
@sampleset_info_option()
@missing_data_threshold_option(multiple=True, default=(3,))
@set_threads
def preprocess_missingness(
    path: Path | str,
    track_name: str,
    progress: bool,
    missing_data_threshold: tuple[int, ...],
    sampleset_info: str | None = None,
) -> None:
    """Aggregate individual missingness data.

    Give --missing-data-threshold several times to summarize several
    thresholds in one run.
    """
    preprocess_mod.preprocess(
        path,
        track=track_name,
        progress=progress,
        sampleset_info=sampleset_info,
        missing_cutoffs=missing_data_threshold,
        preprocess_sum=False,
    )


@click.command("thresholds")
@path_argument(exists=True, dir_okay=True, nargs=1)
@workers_option(default=1)
@threads_option(default=1)
@memory_limit_option()
@track_name_option()
@log_level()
@progress_option()
@missing_data_threshold_option(default=3, deprecated_alias=True)
@max_positions_option()
@click.option(
    "-o",
    "--output",
    type=click.Path(dir_okay=False),
    help=(
        "Also write the thresholds to this file (YAML) for `pbview mask "
        "generate`, and the report on the state they were computed in next to "
        "it, as <name>.report.yml"
    ),
)
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Overwrite existing --output files (the thresholds and the report)",
)
@set_threads
def preprocess_thresholds(
    path: Path | str,
    track_name: str,
    progress: bool,
    missing_data_threshold: int = 3,
    max_positions: int | None = None,
    output: str | None = None,
    force: bool = False,
) -> None:
    """Compute thresholds for missingness and sum data.

    Genomes with more positions than --max-positions are sampled at
    evenly spaced positions, so the numbers are estimates; use
    --max-positions 0 for the exact values. The missingness summary
    for the chosen threshold must have been created with `pbview
    preprocess missingness`. With --output the thresholds are also
    written as a threshold file with the values the app starts with, and
    the genome, the sample sets and the statistics behind the thresholds
    as a report next to it (thresholds.yml gives thresholds.report.yml).
    """
    if output is not None and not force:
        files = (Path(output), report_path_for(output))
        existing = [str(f) for f in files if f.exists()]
        if existing:
            raise click.ClickException(
                f"{', '.join(existing)} exists; use --force to overwrite"
            )
    with missing_summary_errors():
        preprocess_mod.compute_thresholds(
            path,
            track_name=track_name,
            progress=progress,
            missing_cutoff=missing_data_threshold,
            output=output,
            max_positions=max_positions,
        )


preprocess.add_command(preprocess_all)
preprocess.add_command(preprocess_sum)
preprocess.add_command(preprocess_missingness)
preprocess.add_command(preprocess_thresholds)
