# pbview

## About

pbview is an application built on
[pbzarr](https://github.com/pbzarr/pbzarr) that provides a CLI and
visualiser to analyze and view genomic data at a base-pair resolution.
Originally developed to deal with sequencing coverage data, current
functionality includes summarizing data across sample sets and
selecting coverage thresholds for generating accessibility masks.

## Status

pbview is under active development and does not yet have an official
release. The final data structure implementation depends heavily on
the pbzarr specification, which itself is in active development.
Therefore, data implementation details may change with short notice,
and CLI/API interfaces may change to provide new functionality.

## PBZ datastore format and extensions

pbview uses the pbzarr [PBZ design
specification](https://github.com/pbzarr/pbzarr/blob/main/docs/DESIGN.md)
for organizing data, and adds additional functionality on top. A `pbz`
archive is a collection of `tracks`, each of which stores per-base
numeric data on a genome reference coordinate system. The following
sections briefly describe `pbview` data conventions and how they
differ from the main `pbz` specification. For more details, see the
[design document](docs/design.md).

### Global genome coordinate system

A main feature of pbview is to allow for summaries of tracks in which
the columns of a track are grouped into smaller analysis units. The
immediate consequence is that track genome coordinates must be shared
among tracks and their summaries. Therefore, pbview makes the
assumption that the reference coordinate system is shared among
**all** tracks. From PBZ format 0.5 (pbzarr 0.9) this is how a store
is laid out: the reference (`contig_id`, `contig_length`) sits in the
root and every track is an array over its `position` axis. Spatial
selections are global and have identical effects on all tracks. This
convention separates global spatial selections from column selections
that apply to individual tracks (see following paragraph).

### Arbitrary column dimensions

Whereas a pbzarr track has dimensions `(position, sample)`, pbview
allows arbitrary column dimension names,
`<column_dim>` (the `position` dimension is shared among all tracks).
Commonly, `<column_dim>=sample`. The data model and the selection
layer treat all column dimension names alike, but the current app
assumes that the base track has `sample` columns.

### Groupings

It is often of interest to group measurement units to calculate
summaries, such as sums or mean values. A track can therefore hold a
grouping which is a boolean `(column, group)` membership matrix. For
example, a `(sample, sample_set)` grouping on a track with `sample`
columns would map samples to sample sets (e.g., populations). pbview
can utilize this information to generate summary tracks with summaries
across the groupings, where values have dimension `(position, group)`.

Every track also has an implicit *identity* grouping with the single
lset `ALL`, which is computed and never stored. Stored groupings, such
as the one created from `--sampleset-info`, always include an `ALL` set
that contains every column, so a summary track always has an `ALL`
column.

### Extension: track metadata

Everything pbview adds is an ordinary array or attribute of the
store, so a pbzarr reader sees them as tracks. Groupings are boolean
arrays `<group_dim>_membership` of dimensions `(column, group)` in the
root, next to the label array of the group dim. Summary tracks record
their origin in attributes (`pbview:source_track`,
`pbview:provenance`, `pbview:column_dim`,
`pbview:source_grouping_hash` and, for missingness,
`pbview:missing_cutoff`), so they are found by their attributes and
never by name. An example for sequencing coverage is shown below:

```text
example.pbz/
├── zarr.json                      # consolidated metadata
├── contig_id                      # (contig,)
├── contig_length                  # int64, (contig,)
├── sample                         # labels, (sample,)
├── depth                          # (ΣL, n_samples), (position, sample)
├── sample_set                     # labels, (sample_set,)
├── sample_set_membership          # bool, (sample, sample_set)
├── depth_sum                      # (ΣL, n_sets), (position, sample_set)
│                                  #   pbview:source_track, provenance, ...
└── depth_missing_cutoff=3         # (ΣL, n_sets), (position, sample_set)
```

## Workflow example: accessibility masks

We provide a working example of converting
[d4](https://github.com/38/d4-format) coverage files into a
genome-wide accessibility mask. Briefly, the steps consist of

1. importing data to a store
2. preprocessing data to compute summaries
3. compute accessibility thresholds
4. export of masks based on thresholds

The examples are based on files stored in the `tests/data` directory
of the pbview repository.

### 1. Data import to datastore

Data import delegates to the pbzarr import engine, which currently
supports `d4` files (direct import from `bam`|`cram` files is also
possible).

```bash
pbview import --track-name depth datastore tests/data/s[1-7].per-base.d4
```

A sample is stored as a separate entity in chunks: an inner chunk
holds 65,536 positions of one sample (`--chunk`), and a shard, which
is a file, holds 1,024 inner chunks of 16 samples (`--shard`,
`--shard-columns`). The viewer reads a track in blocks of one sample
and 2,097,152 positions (`PBVIEW_READ_POSITIONS`), so a selection of a
few samples reads only the corresponding chunks.

### 2. Data preprocessing

In order to calculate accessibility thresholds, we need to process the
`depth` track to generate `sum` and `missingness` summaries. These can
be generated individually with `pbview preprocess sum` and `pbview
preprocess missingness`, or together as follows:

```bash
pbview preprocess all --track-name depth \
    --missing-data-threshold 3 \
    --sampleset-info tests/data/sampleset_info.tsv datastore
```

`--sampleset-info` takes a two-column, whitespace-separated table of
sample and sample set names. Samples that are not listed belong only to
the `ALL` set, and rows for unknown samples are ignored. The grouping
is written to the track, so later commands, including `pbview serve`,
find it in the store.

The `sum` summary adds all coverage data by sample set. Genomic
regions with excessive coverage often correspond to repeats or
collapsed assembly regions, whereas too little coverage may indicate
hard to sequence regions. By default, the output track is called
`<track_name>_sum`.

The `missingness` summary assigns missing data status to individual
bases based on a missing data threshold. The goal is to identify
regions with high missingness. Bases with coverage at or below
`--missing-data-threshold` (default 3) are called missing. The option
can be given several times, for example `--missing-data-threshold 3
--missing-data-threshold 5`, to summarize several thresholds in one
run. The output track is called
`<track_name>_missing_cutoff=<threshold>`.

### 3. Accessibility thresholds

The coverage track and summaries can be interactively explored with
the command `pbview serve datastore`, which prints the address to open
(add `--show` to open a browser window). The app will present tables with
information on accessibility and threshold values that the user can
modify in the interactive plots. The tables also include suggested
thresholds based on recommendations from the literature. When
satisfied, thresholds can be exported from the main page by pressing
the `Export thresholds` button, which will produce a `yaml` file. The
`Export report` button next to it writes `thresholds.report.yml`, a
snapshot of the state the thresholds were chosen in: the genome, the
selected contigs and samples, and for each sample set its size, the
thresholds, the statistics behind them and the cutoffs they suggest.
Only the thresholds file is read by the other commands.

The Coverage and Missingness tables summarize the results for each
threshold, including the number of accessible bases. In addition, the
Summary page has a table with the number of accessible bases that is a
combination of the coverage and missingness thresholds. The table is
initially empty but can be computed by ticking the box `Calculate
combined accessibility`; it is subsequently updated when the selection
or the missing cutoff changes. The combined summary is also written to
the report, and `pbview preprocess thresholds` prints it to the
console. If the upper coverage threshold is at or above the coverage
where sums are clipped (`PBVIEW_MAX_COVERAGE_PER_SAMPLE` per sample,
at most `PBVIEW_MAX_COVERAGE_BIN`), `upper_reaches_cap` is set and the
count includes positions above the threshold.

Alternatively, but not recommended, accessibility thresholds can be
obtained directly with the CLI. This will use thresholds estimated
from data and, with option `-o`, writes them to a threshold file:

```bash
pbview preprocess thresholds datastore -o thresholds.yml
```

The file holds the values the app starts with: coverage thresholds
from the coverage distribution of each sample set, and
`max_missing_samples` set to half of the samples in the set. The
command will also output a report, `thresholds.report.yml`. The
command checks that the missingness summary for the chosen
`--missing-data-threshold` (default 3) exists and stops with an error
otherwise. Existing files are only overwritten with `--force`.

The coverage statistics behind the defaults (mean, median, standard
deviation and a high quantile) are computed over the whole genome. For
genomes with more than 50 million positions they are estimated from
evenly spaced positions instead, which is much faster and moved the
thresholds by less than 0.3% on a 660 Mbp store. Change the limit with
`--max-positions N` (also on `pbview serve`, where the coverage and
missingness pages use it for the current selection and say so), or set
the environment variable `PBVIEW_MAX_POSITIONS`; `--max-positions 0` uses every
position. Masks are always computed from all positions.

### 4. Export of masks

Once a threshold file `thresholds.yml` has been obtained, the final
step is to generate a mask:

```bash
pbview mask generate datastore thresholds.yml -o datastore_mask
```

Note that this will generate a separate output store consisting of
boolean masks. The store is a pbzarr store, like the data store: the
reference is in its root, and the thresholds that it was generated
with are in the attributes of the root (`pbview:thresholds`). A mask
store from an earlier version (a plain Zarr store with `contigs` and
`offsets`) is not read; generate it again. An existing output is
never overwritten. By default each sample set uses the missing-data
threshold recorded in the threshold file. Give
`--missing-data-threshold` (several times for several thresholds) to
generate masks for those thresholds instead; the layers that depend on
the threshold, `accessible` and `excluded_missing`, then get a
`missing_cutoff` dimension.

> [!NOTE]
> Masks can be either *inclusive*, whereby a locus marked with `True`
> means "keep the locus"; *accessibility* refers to such a mask.
> Alternatively, masks are *exclusive*, whereby a locus marked `True`
> is filtered out. By convention, these masks are prefixed with
> `excluded_`.

Finally, a mask can be exported with `pbview mask export`. For a mask
generated for several thresholds, choose one with
`--missing-data-threshold`.

## Running on a remote machine

`pbview serve` listens on `localhost` only, so only a browser on the same
machine can reach it. To run it on a compute node and view it on your
laptop, listen on an address the laptop's connection can reach and
forward the port with ssh, as for a Jupyter notebook:

1. On the compute node: `pbview serve --address 0.0.0.0 --port 8080 STORE`
2. On your laptop: `ssh -L 8080:NODE:8080 user@login-node`, where `NODE`
   is the host name of the compute node.
3. On your laptop, open <http://localhost:8080>.

If you forward a different local port, for example `-L 9000:NODE:8080`,
the browser connects as `localhost:9000` and the server refuses the
websocket connection unless you allow that origin:
`--allow-websocket-origin localhost:9000` (repeatable; `localhost` and the
port served on stay allowed).

> [!WARNING]
> The app has no login. With `--address 0.0.0.0` everyone who can reach the
> node and port can use it and read the data, and the app logs a warning.
> If the cluster lets you ssh to the compute nodes, you can keep the
> default address and jump through the login node instead:
> `ssh -J user@login-node -L 8080:localhost:8080 user@NODE`.
> Earlier versions listened on all interfaces by default.

## Principal component analysis of the samples

How do the samples relate to each other? `pbview pca` (and the PCA page
of the app) runs a principal component analysis of the coverage with the
samples as the features, so each sample gets a coordinate on every
component. Samples that cluster have similar coverage along the genome;
a sample far from its sample set, or two samples that swap places, stand
out.

```bash
pbview pca datastore -o datastore_pca
```

This writes `datastore_pca.scores.tsv` (the loading of each sample on
each component, and its sample sets) and `datastore_pca.variance.tsv`
(eigenvalue and explained variance of each component).

- The data are the mean coverage of every sample in non-overlapping
  windows of `--window-size` positions (default 10,000, or
  `PBVIEW_PCA_WINDOW_SIZE`) inside the contigs. Contigs shorter than
  the window have none, and the last positions of a contig that do not
  fill a window are not used.
- Every sample is divided by its mean coverage over the windows, so the
  first component is not the sequencing depth, and then centred.
- The contigs and samples can be restricted with `--min-contig-length`,
  `--max-contig-length` and `--sample-set` (repeatable).
- The computation is out of core: one pass over the data with Dask,
  reading only the chunks that hold windows, and only the
  samples x samples covariance is kept in memory, so the size of the
  genome does not matter for the memory.

In the app the PCA runs when you press **Run PCA** (it reads the whole
selection, which takes a while for a large genome), for the current
contig and sample selection. The page says when the selection or the
window size has changed since the last run.

## Development note

This library is inspired by
[d4explorer](https://github.com/percyfal/d4explorer). `d4explorer`
stores data in individual `d4` files, making data management difficult
and comes with scalability problems. By utilising the virtues of
`Zarr`, pbview is an attempt to address these issues.

Development initially started with a manual adaptation of `d4explorer`
code to use `pbzarr`. Recently, Claude has been used as an assistant
to speed up implementation, but the main direction and ideas are
developed by the author.
