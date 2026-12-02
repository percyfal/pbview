"""
Classes for viewing Track
"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-09-01"

from abc import abstractmethod
from typing import Any

import holoviews as hv
import hvplot.pandas  # noqa
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models.widgets.tables import NumberFormatter
from panel.viewable import Viewer

from pbview import config
from pbview.model.indicators import coverage_indicators, missingness_indicators
from pbview.model.joint import combined_indicators
from pbview.model.selection import SelectionStateBase
from pbview.model.track import Track, sample_stride
from pbview.view.coordinates import active_genome_size

from .plots import hist_boxplot

pn.extension("tabulator")


def selection_stride(coord, state: SelectionStateBase, track: Track, max_positions):
    """Every k-th selected position is counted (k=1 means every position is counted)."""
    n = coord.resolve_for(track, state.datastore.genome).intervals.n_positions
    return sample_stride(n, max_positions)


def estimate_label(stride: int) -> str:
    """Short text for plot titles and table columns; empty for exact values."""
    return f"estimated from every {stride}th position" if stride > 1 else ""


def titled(name: str, stride: int) -> str:
    """`name`, followed by how the values were estimated."""
    label = estimate_label(stride)
    return f"{name} ({label})" if label else name


def estimate_note(coord, state: SelectionStateBase, track: Track, max_positions: int):
    """Markdown note that says when histograms are estimated, else empty."""
    n = coord.resolve_for(track, state.datastore.genome).intervals.n_positions
    stride = sample_stride(n, max_positions)
    if stride == 1:
        return pn.pane.Markdown("")
    return pn.pane.Markdown(
        f"*Estimated from every {stride}th of {n:,} selected positions "
        f"(`--max-positions {max_positions:,}`); `--max-positions 0` uses all.*"
    )


class TrackIndicatorTableBase(Viewer):
    state = param.ClassSelector(class_=SelectionStateBase, is_instance=True)
    hist_rxs = param.Dict()  # {sample_set: ((counts, bins))}
    max_positions = param.Integer(
        default=0, bounds=(0, None), doc="Max number of positions counted; 0 counts all"
    )
    formatters = {}

    def __init__(self, **params):
        super().__init__(**params)
        deps = (
            list(self.hist_rxs.values()) + [self.state.param.coord] + self._extra_deps
        )
        self._df_rx = pn.bind(self._build_df, *deps)

    @property
    def _extra_deps(self, **params):
        retval = []
        return retval

    def _mark_estimates(self, df: pd.DataFrame, coord) -> pd.DataFrame:
        """Add a `sampling` column when the histograms are estimates."""
        track = self.state.track()
        stride = selection_stride(coord, self.state, track, self.max_positions)
        if stride > 1:
            df["sampling"] = estimate_label(stride)
        return df

    def __panel__(self):
        return pn.widgets.Tabulator(
            self._df_rx,
            disabled=True,
            layout="fit_data_table",
            sizing_mode="stretch_width",
            formatters=self.formatters,
        )


class TrackIndicatorCoverageTable(TrackIndicatorTableBase):
    right = {"text_align": "right"}
    formatters = {
        "lower_by_sample": NumberFormatter(format="0.0", **right),
        "upper_by_sample": NumberFormatter(format="0.0", **right),
        "frac_active_genome": NumberFormatter(format="0.0%", **right),
        "frac_full_genome": NumberFormatter(format="0.0%", **right),
        "mean": NumberFormatter(format="0.0", **right),
        "60%": NumberFormatter(format="0.0", **right),
        "70%": NumberFormatter(format="0.0", **right),
        "80%": NumberFormatter(format="0.0", **right),
        "90%": NumberFormatter(format="0.0", **right),
        "med + 1std": NumberFormatter(format="0.0", **right),
        "med + 2std": NumberFormatter(format="0.0", **right),
        "std": NumberFormatter(format="0.0", **right),
    }

    def __init__(self, page, **params):
        self._page = page
        super().__init__(**params)

    @property
    def _extra_deps(self, **params):
        retval = []
        for s in self.hist_rxs:
            retval.append(self.state.param[f"lower_coverage_{s}"])
            retval.append(self.state.param[f"upper_coverage_{s}"])
        retval.append(self._page.param.by_sample)
        return retval

    def _build_df(self, *args):
        n = len(self.hist_rxs)
        hists = args[:n]
        coord = args[n]
        thresh = args[n + 1 : -1]
        by_sample = args[-1]

        track = self.state.track()
        rows = []
        for i, s in enumerate(self.hist_rxs):
            n_samples = track.n_selected(coord.with_sample_sets([s]).column)
            n = n_samples if by_sample else 1
            counts, bins = hists[i]
            lo, up = thresh[2 * i], thresh[2 * i + 1]
            genome = self.state.datastore.genome
            indicators = coverage_indicators(
                counts,
                bins,
                lo,
                up,
                n_samples,
                active_size=active_genome_size(coord, genome),
                genome_size=genome.size,
                by_sample=by_sample,
            )
            rows.append({"sample_set": s, **indicators.as_row()})
        return self._mark_estimates(pd.DataFrame(rows), coord)


class TrackIndicatorMissingnessTable(TrackIndicatorTableBase):
    right = {"text_align": "right"}
    formatters = {
        "max_missing_samples_by_sample": NumberFormatter(format="0.0%", **right),
        "frac_active_genome": NumberFormatter(format="0.0%", **right),
        "frac_full_genome": NumberFormatter(format="0.0%", **right),
    }

    @property
    def _extra_deps(self, **params):
        retval = []
        for s in self.hist_rxs:
            retval.append(self.state.param[f"max_missing_samples_{s}"])
        return retval

    def _build_df(self, *args):
        n = len(self.hist_rxs)
        hists = args[:n]
        coord = args[n]
        miss = args[n + 1 :]

        track = self.state.track()
        rows = []
        for i, s in enumerate(self.hist_rxs):
            counts, bins = hists[i]
            n_samples = track.n_selected(coord.with_sample_sets([s]).column)
            genome = self.state.datastore.genome
            indicators = missingness_indicators(
                counts,
                bins,
                miss[i],
                n_samples,
                active_size=active_genome_size(coord, genome),
                genome_size=genome.size,
            )
            rows.append({"sample_set": s, **indicators.as_row()})
        return self._mark_estimates(pd.DataFrame(rows), coord)


class TrackIndicatorCombinedTable(TrackIndicatorTableBase):
    """What the thresholds of the Coverage and Missingness pages keep together.

    `hist_rxs` hold the joint histogram of each sample set (None until it is
    counted). Moving a threshold only slices them.
    """

    right = {"text_align": "right"}
    formatters = {
        "frac_active_genome": NumberFormatter(format="0.0%", **right),
        "frac_full_genome": NumberFormatter(format="0.0%", **right),
    }
    columns = (
        "sample_set",
        "lower",
        "upper",
        "max_missing_samples",
        "accessible_bp",
        "frac_active_genome",
        "frac_full_genome",
        "upper_reaches_cap",
    )

    @property
    def _extra_deps(self, **params):
        retval = []
        for s in self.hist_rxs:
            retval.append(self.state.param[f"lower_coverage_{s}"])
            retval.append(self.state.param[f"upper_coverage_{s}"])
            retval.append(self.state.param[f"max_missing_samples_{s}"])
        return retval

    def _build_df(self, *args):
        n = len(self.hist_rxs)
        joints = args[:n]
        coord = args[n]
        thresh = args[n + 1 :]
        if any(j is None for j in joints):  # not counted yet
            return pd.DataFrame(columns=list(self.columns))
        genome = self.state.datastore.genome
        rows = []
        for i, s in enumerate(self.hist_rxs):
            lower, upper, max_missing = thresh[3 * i : 3 * i + 3]
            indicators = combined_indicators(
                joints[i],
                lower,
                upper,
                max_missing,
                active_size=active_genome_size(coord, genome),
                genome_size=genome.size,
            )
            rows.append(
                {
                    "sample_set": s,
                    "lower": lower,
                    "upper": upper,
                    "max_missing_samples": max_missing,
                    **indicators.as_row(),
                }
            )
        return self._mark_estimates(pd.DataFrame(rows), coord)


class TrackCombinedPage(Viewer):
    """Positions that the coverage and missingness thresholds keep together.

    This needs a pass over the data, longer than the histograms of the other
    pages (it counts the pairs of coverage and missing samples, see
    `pbview.model.joint`), so it waits until `calculate` is set. It is then
    counted again only when the selection or the missing cutoff changes;
    moving a threshold recomputes nothing.
    """

    track = param.ClassSelector(class_=Track, is_instance=True)
    state = param.ClassSelector(class_=SelectionStateBase, is_instance=True)
    calculate = param.Boolean(
        default=False,
        doc="Count the positions that the thresholds keep together",
    )
    max_positions = param.Integer(
        default=0, bounds=(0, None), doc="Most positions to count; 0 counts all"
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._names = self.track.groups("sample_set", self.state.coord.column)
        self._all_rx = pn.rx(self._compute_all)(
            self.param.calculate,
            self.state.param.coord,
            self.state.param.missing_cutoff,
        )
        self._hist_rx = {
            s: pn.rx(lambda joints, s=s: None if joints is None else joints[s])(
                self._all_rx
            )
            for s in self._names
        }
        self._table = TrackIndicatorCombinedTable(
            state=self.state,
            hist_rxs=self._hist_rx,
            max_positions=self.max_positions,
        )

    def _compute_all(self, calculate, coord, missing_cutoff):
        """{sample set: JointHist} for every sample set, in one pass; None
        until `calculate` is set."""
        if not calculate:
            return None
        genome = self.state.datastore.genome
        return self.track.joint_hist_many(
            {
                s: coord.with_sample_sets([s]).resolve_for(self.track, genome)
                for s in self._names
            },
            missing_cutoff=missing_cutoff,
            max_positions=self.max_positions,
        )

    def _hint(self, calculate):
        if calculate:
            return pn.pane.Markdown("")
        return pn.pane.Markdown(
            "*Not counted yet: it takes one more pass over the data. "
            "Tick the box to count it; it is then updated when the "
            "selection or the missing cutoff changes.*"
        )

    def __panel__(self):
        box = pn.widgets.Checkbox.from_param(
            self.param.calculate, name="Calculate combined accessibility"
        )
        return pn.Column(box, pn.bind(self._hint, self.param.calculate), self._table)

    @property
    def table(self):
        return self._table


class TrackView(Viewer, param.ParameterizedABC):
    """Base abstract class for track views"""

    state = param.ClassSelector(class_=SelectionStateBase)

    def __init__(self, track: Track, **params):
        super().__init__(**params)
        self.track = track

    @abstractmethod
    def __panel__(self) -> Any:
        pass


class _TrackPlotView(TrackView, param.ParameterizedABC):
    """Generic TrackPlotView class"""

    maxbins = param.Integer(default=1000, bounds=(0, None), doc="Maximum bin size")
    sample_set = param.String(
        default=config.DEFAULT_GROUPING_SET, doc="Sample set to plot"
    )
    by_sample = param.Boolean(default=False)
    max_positions = param.Integer(
        default=0, bounds=(0, None), doc="Max number of positions counted; 0 counts all"
    )

    def _title(self, coord, name: str) -> str:
        """Plot title: the name, and how it was estimated."""
        return titled(
            name, selection_stride(coord, self.state, self.track, self.max_positions)
        )

    @property
    def coord(self):
        return self.state.coord.with_sample_sets(sample_sets=[self.sample_set])

    @property
    def n_samples(self) -> int:
        return self.track.n_selected(self.coord.column)


class TrackCoverageView(_TrackPlotView):
    def __init__(self, page, hist_rx, **params):
        super().__init__(**params)
        self._page = page
        self._hist_rx = hist_rx
        lo = self.state.param[f"lower_coverage_{self.sample_set}"]
        hi = self.state.param[f"upper_coverage_{self.sample_set}"]
        self.plot = pn.bind(
            self._plot,
            self._hist_rx,
            lo,
            hi,
            page.param.by_sample,
            self.state.param.coord,
        )

    def _plot(self, hist_data, lower, upper, by_sample, coord):
        n = self.n_samples if by_sample else 1
        counts, bins = hist_data
        df = pd.DataFrame({"coverage": bins, "count": counts})
        scatter = df.hvplot.scatter(
            x="coverage", y="count", title=self._title(coord, self.sample_set)
        ).opts(shared_axes=False)
        band = hv.VSpan(lower / n, upper / n).opts(color="grey", alpha=0.2)
        return (scatter * band).opts(shared_axes=False)

    def __panel__(self):
        return pn.Column(
            pn.Row(
                self.state.param[f"lower_coverage_{self.sample_set}"],
                self.state.param[f"upper_coverage_{self.sample_set}"],
            ),
            self.plot,
        )


class TrackMissingnessView(_TrackPlotView):
    def __init__(self, hist_rx, **params):
        super().__init__(**params)
        self._hist_rx = hist_rx
        max_missing_samples = self.state.param[f"max_missing_samples_{self.sample_set}"]
        self.maxbins = self.track.n_selected(self.state.coord.column)

        self.plot = pn.bind(
            self._plot, self._hist_rx, max_missing_samples, self.state.param.coord
        )

    def _plot(self, hist_data, max_missing_samples, coord):
        counts, bins = hist_data
        df = pd.DataFrame({"missingness": bins, "count": counts})
        scatter = df.hvplot.scatter(
            x="missingness", y="count", title=self._title(coord, self.sample_set)
        ).opts(shared_axes=False)
        band = hv.VSpan(0, max_missing_samples).opts(color="grey", alpha=0.2)
        return (scatter * band).opts(shared_axes=False)

    def __panel__(self):
        return pn.Column(
            pn.Row(self.state.param[f"max_missing_samples_{self.sample_set}"]),
            self.plot,
        )


# FIXME: add annotation-based views
class TrackCoveragePage(Viewer):
    """Track coverage summary page.

    Container and viewer for multiple TrackCoverageView instances.
    """

    track = param.ClassSelector(class_=Track, is_instance=True)
    state = param.ClassSelector(class_=SelectionStateBase, is_instance=True)
    active_sets = param.ListSelector(default=[], objects=[])  # populated in __init__
    by_sample = param.Boolean(default=False, doc="Normalize coverages by sample size")
    maxbins = param.Integer(default=100)
    maxbins_default = param.Dict(default={})
    max_positions = param.Integer(
        default=0, bounds=(0, None), doc="Most positions to count; 0 counts all"
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._names = self.track.groups("sample_set", self.state.coord.column)
        self.param.active_sets.objects = list(self._names)
        self.active_sets = list(self._names)

        # All sample sets of a selection are computed together, so the
        # data are read once; each set's rx picks its histogram
        self._all_rx = pn.rx(self._compute_all)(self.state.param.coord)
        self._hist_rx = {
            s: pn.rx(self._pick_hist)(
                self._all_rx, s, self.state.param.coord, self.param.by_sample
            )
            for s in self._names
        }
        self._boxplot = pn.bind(
            self._make_boxplot,
            *self._hist_rx.values(),
        )
        self._boxplot_names = list(self._hist_rx.keys())

        self._plots = {
            s: TrackCoverageView(
                page=self,
                track=self.track,
                state=self.state,
                sample_set=s,
                hist_rx=self._hist_rx[s],
                maxbins=self.maxbins,
                by_sample=self.by_sample,
                max_positions=self.max_positions,
            )
            for s in self._names
        }

        self._table = TrackIndicatorCoverageTable(
            page=self,
            state=self.state,
            hist_rxs=self._hist_rx,  # dict of rx
            max_positions=self.max_positions,
        )

    def __panel__(self):
        # active-set widget drives the plot grid; table shows all sets always
        chooser = pn.widgets.CheckBoxGroup.from_param(
            self.param.active_sets, inline=True
        )
        plot_grid = pn.bind(self._render_plots, self.param.active_sets)
        note = pn.bind(
            estimate_note,
            self.state.param.coord,
            state=self.state,
            track=self.track,
            max_positions=self.max_positions,
        )
        return pn.Column(
            pn.Row(chooser, self.param.by_sample),
            note,
            self._table,
            self._boxplot,
            plot_grid,
        )

    def _resolved(self, coord, sample_set):
        return coord.with_sample_sets([sample_set]).resolve_for(
            self.track, self.state.datastore.genome
        )

    def _compute_all(self, coord):
        """{sample set: (counts, bins)} for every sample set, in one pass."""
        return self.track.coverage_hist_many(
            {s: self._resolved(coord, s) for s in self._names},
            bins={s: np.arange(self.maxbins_default[s] + 1) for s in self._names},
            max_positions=self.max_positions,
        )

    def _pick_hist(self, hists, sample_set, coord, by_sample):
        counts, bins = hists[sample_set]
        if by_sample:
            bins = bins / len(self._resolved(coord, sample_set).labels)
        return counts, bins

    def _render_plots(self, active):
        return pn.GridBox(*[self._plots[s] for s in active], ncols=2)

    def _make_boxplot(self, *hist_tuples):
        hists = {}
        values = {}
        for name, (counts, bins) in zip(self._boxplot_names, hist_tuples):
            hists[name] = counts
            values[name] = bins
        color_map = self.state.datastore.sample_set_colors
        return hist_boxplot(
            hists,
            values,
            color_map=color_map,
            responsive=True,
            height=400,
            title=titled(
                "Coverage distribution",
                selection_stride(
                    self.state.coord, self.state, self.track, self.max_positions
                ),
            ),
        )

    @property
    def table(self):
        return self._table


class TrackMissingnessPage(Viewer):
    track = param.ClassSelector(class_=Track, is_instance=True)
    state = param.ClassSelector(class_=SelectionStateBase, is_instance=True)
    active_sets = param.ListSelector(default=[], objects=[])  # populated in __init__
    max_positions = param.Integer(
        default=0, bounds=(0, None), doc="Most positions to count; 0 counts all"
    )

    def __init__(self, **params):
        super().__init__(**params)
        self._names = self.track.groups("sample_set", self.state.coord.column)
        self.param.active_sets.objects = list(self._names)
        self.active_sets = list(self._names)
        self.maxbins = self.track.n_selected(self.state.coord.column)
        self._all_rx = pn.rx(self._compute_all)(
            self.state.param.coord, self.state.param.missing_cutoff
        )
        self._hist_rx = {
            s: pn.rx(lambda hists, s=s: hists[s])(self._all_rx) for s in self._names
        }

        self._plots = {
            s: TrackMissingnessView(
                track=self.track,
                state=self.state,
                sample_set=s,
                hist_rx=self._hist_rx[s],
                max_positions=self.max_positions,
            )
            for s in self._names
        }

        self._table = TrackIndicatorMissingnessTable(
            state=self.state,
            hist_rxs=self._hist_rx,  # dict of rx
            max_positions=self.max_positions,
        )

    def _compute_all(self, coord, missing_cutoff):
        """{sample set: (counts, bins)} for every sample set, in one pass."""
        return self.track.missingness_hist_many(
            {
                s: coord.with_sample_sets([s]).resolve_for(
                    self.track, self.state.datastore.genome
                )
                for s in self._names
            },
            missing_cutoff=missing_cutoff,
            max_positions=self.max_positions,
        )

    def _render_plots(self, active):
        return pn.GridBox(*[self._plots[s] for s in active], ncols=2)

    def __panel__(self):
        # active-set widget drives the plot grid; table shows all sets always
        chooser = pn.widgets.CheckBoxGroup.from_param(
            self.param.active_sets, inline=True
        )
        plot_grid = pn.bind(self._render_plots, self.param.active_sets)
        note = pn.bind(
            estimate_note,
            self.state.param.coord,
            state=self.state,
            track=self.track,
            max_positions=self.max_positions,
        )
        return pn.Column(
            pn.Row(chooser, self.state.param.missing_cutoff),
            note,
            self._table,
            plot_grid,
        )

    @property
    def table(self):
        return self._table
