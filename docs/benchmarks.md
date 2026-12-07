# gpuwm-ocean: benchmark recipes

A benchmark recipe names a real-Earth case and what to run on it. `gpuwm-ocean bench` runs a
recipe from a fresh installation (it fetches the public inputs, builds the case, runs it, and
times each stage apart) and writes `receipt.json`. `gpuwm-ocean report` prints the figures from
that receipt. Every figure is measured by the run and written into the receipt when the run ends;
the report reads them and computes none of its own.

A recipe runs the package as installed, with its defaults: the forward is the fast forward path
(docs/options.md), numerics are the default ones. Nothing has to be switched on for the fastest
supported configuration. The receipt writes down every `GPUWM_` and `CUPY_` environment switch
that was set, so a run with `GPUWM_OCEAN_FAST=0` or `GPUWM_NUMERICS=strict` says so.

## The recipes

The recipe files are in the package, `gpuwm_ocean/recipes/` (`gpuwm-ocean bench --list` lists them).

| Recipe | Kind | Case | Run | Output |
|---|---|---|---|---|
| `forward-1deg-30d` | forward | 1 degree real case of 2025-11-08, WOA23 start, analysed air | 30 days | surface fields every day, end state |
| `forward-1deg-1y` | forward | 1 degree real case of 2025-11-08, WOA23 start, analysed air | 365 days | surface fields every 5 days, end state |
| `forward-025deg-30d` | forward | 0.25 degree real case of 2025-11-08, WOA23 start, analysed air | 30 days | surface fields every day, end state |
| `forward-025deg-1y` | forward | 0.25 degree real case of 2025-11-08, WOA23 start, analysed air | 365 days | surface fields every 5 days, end state |
| `adjoint-1deg-release` | adjoint-test | 1 degree real case of 2025-11-08, WOA23 start, stand-in air | spin-up 96 steps, windows of 1 and 6 steps, the release-cut size | the adjoint test's own receipt |

The 1 degree grid is 180 x 360 cells with 30 levels and a step of 900 s (96 steps a simulated day);
the 0.25 degree grid is 720 x 1440 cells with 30 levels and a step of 600 s (144 steps a day).
A year is 365 days of forecast (35,040 and 52,560 steps); simulated years per day count a year as
365.25 days.

The surface fields written at each output time are the sea-surface temperature and salinity, the
surface current, the sea level, the boundary-layer depth and the sea-ice concentration and
volume, as float32 2-D arrays (`output/dayNNNN.npz`); the end state is the whole model state in
float64 (`end_state.npz`), from which a run can be continued.

## Running a recipe

Install the package with its card extra and the real-data extra (docs/install.md), then:

```
gpuwm-ocean bench --list
gpuwm-ocean bench forward-1deg-30d --out bench/forward-1deg-30d
gpuwm-ocean report bench/forward-1deg-30d/receipt.json
```

`bench` does, in order, each timed apart:

1. **fetch**: the public inputs of the case's date into the data folder (`--data`, default as
   `gpuwm-ocean fetch`): ETOPO 2022, WOA23, OISST v2.1 and the GFS start, and for a forward
   recipe the analysed air for the days of the run. Files already there are not fetched again.
2. **build the case** (`gpuwm-ocean init`) into `OUT/case/`, holding the analysed air for the
   days of the run. A case already there that holds enough air is used again (the receipt says so).
3. **the run**. A forward recipe: the model is built, the first `warmup_steps` steps (12) are
   run and timed apart (the first run of the fast forward path compiles its kernels and captures
   its CUDA graphs; CuPy keeps the compiled kernels for later runs), then the rest of the forecast
   is run and timed. The warm-up steps are part of the forecast: the end state is that of one
   run of all the steps. The time spent writing output is measured apart (the card is
   synchronized before each write, so the steps already queued count as steps). An adjoint-test
   recipe runs `gpuwm-ocean adjoint-test` as the recipe says and times it whole.

The card memory is read before the model is built and then every 0.25 s from the end of the
warm-up to the end of the run (every 1 s through an adjoint test), with one reading at each
output time.

Options of `bench`: `--days N` runs N days instead of the recipe's; `--air standin` runs the
stand-in air slab of 0.1.1 instead of the analysed air; `--case DIR` uses a case already built
and skips the fetch and the build (the receipt then has no prepare times). Each override is
written in the receipt and printed by the report.

## What the report prints

From the receipt, for a forward recipe:

- the recipe and its case;
- the package: name, version, the git commit when it runs from a checkout, and the sha256 of the
  package's own files (the same for every installation of one build);
- the cards and their layout: how many, the name the driver gives, memory, compute capability
  (one card holds the whole grid);
- the forward (fast forward path or reference kernels), the numerics, the switches set and the
  overrides of the recipe;
- prepare: the fetch and the case build, in seconds;
- steps (warm-up and timed), the step and the mean step, simulated days, the air;
- **warm step**: the mean wall time of a timed step, in ms, without the output writes, and the
  **simulated years per day** of the timed steps;
- **forecast and output**: the wall time from building the model to the end state written, in
  minutes (model build, warm-up, steps, output), and its simulated years per day;
- output: files and bytes;
- **peak card memory**: the most memory in use on the card (all processes on it, so on a shared
  card other jobs count), the memory in use before the model was built, and the most the model's
  arrays held (the CuPy pool);
- whether the end state is finite.

For an adjoint-test recipe: the spin-up, windows and size, the wall time, whether every check
passed and the release rule held, and the peak card memory.

`report --markdown` prints one table row a receipt, for several receipts at once; `report
--json` prints the figures as JSON.

## Time and space a recipe needs

The 0.25 degree recipes hold about 11 GiB in the CuPy pool on the fast forward path, the 1 degree
ones under 1 GiB; one card of 16 GB or more runs every forward recipe. The adjoint test at the
release-cut size on a real 1 degree case peaked at 23,392 MiB in use on a 32 GB sm_120 card and
took 2 h 20 min there (the release gate of 0.1.1, CuPy pool capped at 24,000 MiB; the case of
2026-11-08). A 0.25 degree year writes 73 surface files of about 30 MB and an end
state of about 1.3 GB. The analysed air of a year is about 1,460 GFS records of about 0.6 MB each.
