"""
Summary page view
"""

from __future__ import annotations

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-09-18"

from io import StringIO

import hvplot.pandas  # noqa
import numpy as np
import pandas as pd
import panel as pn
import param
from bokeh.models import CDSView, ColumnDataSource, GroupFilter, HoverTool
from bokeh.plotting import figure

from pbview.model.report import report_from_state
from pbview.model.selection import SelectionStateBase
from pbview.model.thresholds import profile_from_state
from pbview.model.track import Track
from pbview.view.track import TrackCombinedPage

pn.extension("tabulator")


class SummaryPage(pn.viewable.Viewer):
    state = param.ClassSelector(class_=SelectionStateBase, is_instance=True)
    track = param.ClassSelector(class_=Track, is_instance=True)

    def __init__(self, coverage_page, missingness_page, **params):
        super().__init__(**params)
        self._suspend = True
        self._color_map = self.state.datastore.sample_set_colors
        self._source = ColumnDataSource(
            data=dict(length=[], mean=[], contig=[], color=[])
        )
        self._source.selected.on_change("indices", self._on_select)

        self._coverage_page = coverage_page
        self._cov_table = coverage_page.table
        self._mis_table = missingness_page.table
        self._combined = TrackCombinedPage(
            state=self.state,
            track=self.track,
            max_positions=coverage_page.max_positions,
        )

        self.state.param.watch(lambda *_: self._refresh(), "coord")
        self.state.param.watch(lambda *_: self._refresh(), "contigs")
        self._refresh()
        self._figure = self._make_figure()
        self._pane = pn.pane.Bokeh(self._figure)
        self._export_btn = pn.widgets.FileDownload(
            label="Export thresholds",
            filename="thresholds.yml",
            callback=self._export_callback,
            button_type="primary",
        )
        self._report_btn = pn.widgets.FileDownload(
            label="Export report",
            filename="thresholds.report.yml",
            callback=self._report_callback,
            button_type="default",
            description=(
                "The genome, the selection and the statistics behind the "
                "thresholds, as they are now"
            ),
        )

    def _export_callback(self):
        profile = profile_from_state(
            self.state,
            datastore_id=self.state.datastore.id,
        )
        return StringIO(profile.to_yaml())

    def _report_callback(self):
        """The report of the current state, next to the thresholds file.

        The histograms are those of the Coverage and Missingness pages, so
        they are not computed again if the pages have shown them.
        """
        profile = profile_from_state(
            self.state,
            datastore_id=self.state.datastore.id,
        )
        report = report_from_state(
            self.state,
            profile,
            self._coverage_page.maxbins_default,
            max_positions=self._coverage_page.max_positions,
        )
        return StringIO(report.to_yaml())

    def _make_figure(self):
        hover = HoverTool(
            tooltips=[
                ("Contig", "@contig"),
                ("Length", "@length"),
                ("Mean coverage", "@mean"),
                ("Total mean coverage", "@total_mean"),
                ("Sample set", "@sample_set"),
            ]
        )
        p = figure(
            x_axis_type="log",
            sizing_mode="stretch_width",
            height=400,
            tools=["box_select", "tap", "pan", "wheel_zoom", "reset", "save", hover],
            active_drag="box_select",
            title="Contig length vs mean coverage",
        )
        renderers = {}
        for s, color in self._color_map.items():
            view = CDSView(filter=GroupFilter(column_name="sample_set", group=s))
            r = p.scatter(
                "length",
                "mean",
                source=self._source,
                view=view,
                fill_color=color,
                line_color=color,
                size=12,
                legend_label=s,
                fill_alpha=0.8,
                line_alpha=1.0,
                nonselection_fill_alpha=0.3,
                nonselection_line_alpha=0.0,
            )
            renderers[s] = r
        return p

    def _refresh(self):
        self._suspend = True
        try:
            df = self._contig_scatter_df()  # includes color, alpha columns
            self._source.data = {c: df[c].to_numpy() for c in df.columns}
        finally:
            self._suspend = False

    def _on_select(self, attr, old, new):
        try:
            if self._suspend:
                return
            genome = self.state.datastore.genome
            if new:
                contigs = sorted(set(self._source.data["contig"][i] for i in new))
            else:
                contigs = list(genome.contigs)  # no selection means all contigs
            if set(contigs) == set(self.state.coord.selected_contigs(genome)):
                return
            self.state.contigs = contigs

        except Exception:
            import traceback

            traceback.print_exc()

    def _contig_scatter_df(self):
        coord = self.state.coord
        genome = self.state.datastore.genome
        names = list(genome.contigs)
        lengths = genome.lengths
        flags = np.zeros(len(names), dtype=np.int8)
        flags[genome.contig_indices(coord.selected_contigs(genome))] = 1
        dflist = []
        for s in self.track.groups("sample_set", coord.column):
            means = self.track.contig_mean_coverage(s)
            n_samples = self.track.n_selected(coord.with_sample_sets([s]).column)
            dflist.append(
                pd.DataFrame(
                    {
                        "sample_set": s,
                        "contig": names,
                        "length": lengths,
                        "mean": means / n_samples,
                        "total_mean": means,
                    }
                )
            )
        df = pd.concat(dflist)
        return df

    def __panel__(self):
        return pn.Column(
            "# Summary",
            pn.Row(self._export_btn, self._report_btn),
            "## Contig summary",
            self._pane,
            "## Coverage",
            self._cov_table,
            "## Missingness",
            self._mis_table,
            "## Combined accessibility",
            self._combined,
        )
