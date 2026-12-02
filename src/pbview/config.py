"""Configuration settings.

This file stores configurations for the entire application such as figure
dimensions and color schemes.
"""

__author__ = "Per Unneberg"
__contact__ = "per.unneberg@scilifelab.se"
__date__ = "2026-09-01"

import os

RAW_CSS = """
        .sidenav#sidebar {
            background-color: WhiteSmoke;
        }
        .title {
            font-size: var(--type-ramp-plus-2-font-size);
        }
    """
DEFAULT_PARAMS = {
    "site": "pbview",
    "theme_toggle": False,
}
SIDEBAR_WIDTH = 300

# Global plot settings
PLOT_WIDTH = 1000
PLOT_HEIGHT = 600
THRESHOLD = 1000  # max number of points to overlay on a plot
PLOT_COLOURS = ["#15E3AC", "#0FA57E", "#0D5160"]

# VCard settings
SIDEBAR_BACKGROUND = "#5CB85D"
VCARD_STYLE = {
    "background": "WhiteSmoke",
}

# Grouping set settings
DEFAULT_GROUPING_SET = "ALL"

# Summary track provenance, written by preprocess and used to find summaries
SUMMARY_SUM = "preprocess_sum"
SUMMARY_MISSINGNESS = "preprocess_missingness"

# Attributes of the arrays that pbview writes to a store: how a summary track
# was made and from what (pbzarr leaves the attributes of an array alone)
ATTR_SOURCE_TRACK = "pbview:source_track"
ATTR_PROVENANCE = "pbview:provenance"
ATTR_COLUMN_DIM = "pbview:column_dim"
ATTR_SOURCE_GROUPING_HASH = "pbview:source_grouping_hash"
ATTR_MISSING_CUTOFF = "pbview:missing_cutoff"
# Attributes of the root of a mask store
ATTR_MASK_SCHEMA_VERSION = "pbview:schema_version"
ATTR_MASK_THRESHOLDS = "pbview:thresholds"
ATTR_MASK_MISSING_CUTOFFS = "pbview:missing_cutoffs"

# Chunking

# Positions in the blocks that raw tracks are read in, one column each: a
# selection of a few samples then reads only their chunks. A block is 8 MiB
# of int32 per column, and 32 columns together are a quarter of a GiB.
READ_POSITIONS: int = int(os.environ.get("PBVIEW_READ_POSITIONS", 2_097_152))
MAX_COVERAGE_BIN: int = int(os.environ.get("PBVIEW_MAX_COVERAGE_BIN", 100_000))
MAX_COVERAGE_PER_SAMPLE: int = int(
    os.environ.get("PBVIEW_MAX_COVERAGE_PER_SAMPLE", 100)
)
# Threshold defaults are estimated from at most this many evenly spaced
# positions (0: use all positions)
MAX_POSITIONS: int = int(os.environ.get("PBVIEW_MAX_POSITIONS", 50_000_000))
# PCA of coverage uses the mean coverage of windows of this many positions
PCA_WINDOW_SIZE: int = int(os.environ.get("PBVIEW_PCA_WINDOW_SIZE", 10_000))


# Dimensions of a track that are not its columns: the position axis, and
# the contig axis of the reference
SPATIAL_DIMS = ["position", "contig"]

# Schema
SCHEMA_VERSION = 1
# Schema of the threshold report (`pbview.model.report`)
REPORT_SCHEMA_VERSION = 1
