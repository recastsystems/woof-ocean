# gpuwm-ocean: the forward, and experimental opt-ins

**The forward.** Since 0.1.1, `run` and `real` (and a Python model's unrecorded runs) take the
fast forward path: fused float64 kernels launched as CUDA graphs (below). `GPUWM_OCEAN_FAST=0`
takes the reference kernels instead, the forward of 0.1.0. The two differ at round-off. `run`
and `real` name the forward they take in one line on stderr, whatever selected it (the
default, `GPUWM_OCEAN_FAST`, `--strict`, `--smooth-forward`), and `run.json` / `real.json`
record it (`config.forward`).

Everything else on this page is **off by default** and **experimental**. With none of it
switched on, a run is byte for byte the run without these options (checked: "Proofs" below).
Each opt-in states its true scope below. None of them has been judged against observations.

| Opt-in | How to turn it on | What changes |
|---|---|---|
| Named model parameters | `--param NAME=VALUE`, `--tuned`; Python `params={...}` | the forecast, through one constant of one kernel |
| Smoothed derivative | `--regularise limiter,ice_ramps`; Python `regularise=(...)` | the tangent-linear and adjoint only; the forecast is untouched (`kpp` is refused here) |
| Smoothed model | `--regularise kpp,limiter,ice_ramps --smooth-forward`; Python `smooth_forward=True` | the forecast runs the smoothed kernels too, and the derivative is that model's |
| Coupling interface | Python `gpuwm_ocean.coupling.OceanCoupler` | an outside atmosphere replaces the stand-in (docs/coupling.md) |
| Real-Earth month in one command | `gpuwm-ocean real --date YYYY-MM-DD --days 30 --out DIR` | nothing in the model: it fetches, builds, runs and draws |
| River runoff | `gpuwm-ocean init ... --runoff dai2017` (or a table's path); `run --runoff off` for a case built with it; Python `runoff="dai2017"` | the forecast: rivers' monthly flow enters the ocean as fresh water (volume) |

## The fast forward path (the default) and the reference kernels

The default forward since 0.1.1. It runs the step of `run` and `real` with the ocean and
sea-ice kernels replaced by fused float64 kernels (`gpuwm_ocean/kernels/fast/`) and the whole
step launched from fixed buffers as CUDA graphs (`gpuwm_ocean/fast_forward.py`). Everything
stays float64. The equations are the reference kernels' ones; what changes is the order of the
float64 operations (the grid's reciprocals taken once, the column pressure integrated once per
column, each tracer face flux computed once, the ice-ocean stress and the barotropic transports
averaged as they are made). So the forecast differs from the reference kernels' at round-off:
not byte for byte.

The reference kernels are the per-operation kernels of 0.1.0, the ones the tangent-linear and
adjoint are generated from. They are one switch away:

```
GPUWM_OCEAN_FAST=0 gpuwm-ocean run --case case1 --days 30 --out month1-reference --maps
```

In Python, `CoupledOceanIce(..., fast=False)` for a model, or `model.run(..., fast=False)` for
one run. Unset, empty or `1` (`on`, `true`, `yes`) is the fast path; `0` (`off`, `false`, `no`)
the reference kernels; any other value is refused by name.

How far the fast path moves a forecast, measured on the real 1 degree case of 2026-11-08 (WOA23
start, stand-in air, default model), wet cells, against the reference kernels. Beside it, for
scale: the reference kernels started from the same state with the ocean temperature moved by one
unit in the last place (one ulp, about 4e-15 K at 20 C).

| Lead | Fast path: T rms / max (K) | One-ulp start: T rms / max (K) | Fast path: surface current u rms / max (m/s) | Fast path: mean SST (C) |
|---|---|---|---|---|
| 6 h | 2.0e-11 / 1.7e-8 | 1.2e-11 / 1.0e-8 | 1.0e-13 / 4.7e-11 | equal to 3e-14 relative |
| 1 day | 2.0e-5 / 1.4e-2 | 2.1e-5 / 1.4e-2 | 7.6e-6 / 3.5e-3 | 7.5e-7 lower |
| 10 days | 1.6e-3 / 0.53 | 1.3e-3 / 0.29 | 4.0e-4 / 6.6e-2 | 1.2e-5 higher |
| 30 days | 3.0e-3 / 0.51 | 3.2e-3 / 0.56 | 4.9e-4 / 6.1e-2 | 6.5e-5 lower |

On the real 0.25 degree case (dt 600 s) the same holds: ocean temperature rms / max difference
2.7e-9 / 8.8e-6 K at 6 h, 8.7e-5 / 8.2e-2 K at 1 day and 7.1e-3 / 2.2 K at 30 days for the fast
path, against 4.4e-9 / 1.5e-5, 8.0e-5 / 5.5e-2 and 6.7e-3 / 2.1 K for the one-ulp start.

The fast path's difference is the size of a one-ulp change of the start at every lead: the
round-off difference of the first step grows at the K-profile mixing's switches (the
boundary-layer depth jumps a level where the bulk Richardson number crosses its critical value),
as any change of the last bits does. The books close on the fast path as they do with the
reference kernels (tests/test_tracer_conservation.py's sums, over the 30 days): volume to 3e-15 of
the fresh water taken, salt to 4e-12 of the salt and water taken, heat to 3e-12 W/m2 (the
reference kernels: 1e-15, 7e-13 and 2e-12 W/m2 on the same run); land cells are the reference
kernels' to the byte.

Against observations the two forwards score the same. From the real 1 degree case of 2025-11-08
(WOA23 start, stand-in air, default model), 30 days on each forward, each day's SST at 00 UTC was
compared with that day's NOAA OISST v2.1 analysis: the 0.25 degree analysis averaged over the 16
cells of each 1 degree cell, on the 38,192 wet cells whose 16 cells are all ocean, weighted by the
cosine of latitude. The global RMSE averaged over the 30 days is 2.1245 K on both (2.124501 K on the
fast path, 2.124496 K on the reference kernels), the mean bias 1.6562 K on both, and on day 30 the
RMSE is 3.1205 K on both. In the same runs the fast path differs from the reference kernels by
3.8e-3 K rms and 0.83 K at most in ocean temperature after 30 days, against 4.3e-3 K and 0.95 K for
a one-ulp start. These numbers compare the two forwards with each other; the size of the RMSE is
the stand-in air's and the model's (docs/ocean.md, "How it behaves"), not a judgement of skill.

Measured speed, on a 16 GB sm_120 card holding the card alone, best of three timed runs after
a warm-up, the same real cases of 2026-11-08 (5 Dec 2026):

| Case | Reference kernels | Fast path | Simulated day (reference / fast) | Card memory (CuPy pool, reference / fast) |
|---|---|---|---|---|
| 1 degree, dt 900 s | 22.1 ms a step | 6.5 ms a step (3.4 times) | 2.12 s / 0.63 s | 0.63 / 0.68 GiB |
| 0.25 degree, dt 600 s | 240 ms a step | 75 ms a step (3.2 times) | 34.6 s / 10.8 s | 10.3 / 10.7 GiB |

The first fast run of a model also compiles the fused kernels and captures the graphs; later
runs of the same model reuse them. The compiled kernels are kept in CuPy's kernel cache
(`~/.cupy/kernel_cache`, or `CUPY_CACHE_DIR`), so only the first run on a card compiles: it says
so in one line on stderr, and `run.json` gives the time apart from the steps (`setup_s`, the
steps in `wall_s`). The graphs are captured again in each new process, which takes little: the
README's 5 degree run (`run --grid idealized-5deg --days 2`) on a 32 GB sm_120 card, with an
empty kernel cache, took 4.21 s to compile and capture before its 96 steps and 0.05 s for the
steps; run again in a new process, 0.04 s and 0.06 s (6 Dec 2026, gpuwm 3.0.11).

### What the fast forward path is made of

The fast forward path is the package's fastest supported forward, and it is the default: a plain
`run`, `real` or `bench` takes it, and no other switch makes the forward faster. Its one switch is
`GPUWM_OCEAN_FAST` (`0` for the reference kernels). Its fused kernels, all float64, in
`gpuwm_ocean/kernels/fast/ocean_fast.cu` (the list `FAST_KERNELS` in `gpuwm_ocean/fast_forward.py`
names the same kernels; tests/test_bench.py checks the two lists against each other both ways):

| Kernel | What it does in a step |
|---|---|
| `ocean_fast_bulk_post` | the bulk fluxes' sign and scale for the ocean, in one launch |
| `ocean_fast_qns_fix` | the basal heat correction of the non-solar heat flux |
| `ocean_fast_add_runoff` | the rivers joining the fresh-water flux |
| `seaice_evp_prep_fast` | the ice strength and the sea-level slope, once a step instead of once a subcycle |
| `seaice_evp_stress_fast` | the EVP stress of each subcycle, with open water skipped |
| `seaice_evp_momentum_accum_fast` | the ice momentum of each subcycle, adding the mean ice-ocean stress as it goes |
| `ocean_bt_step_eta_accum_fast` | the barotropic sea level of each substep, adding the mean transports as it goes |
| `ocean_bt_step_uv_fast` | the barotropic velocity of each substep, the grid's reciprocals taken once |
| `ocean_baroclinic_mom_u_fast` | the baroclinic u momentum, the column pressure integrated once a column |
| `ocean_baroclinic_mom_v_fast` | the baroclinic v momentum, beside u on a second stream |
| `ocean_kpp_mixing_fast` | the K-profile mixing, its column scans in one pass |
| `ocean_tracer_face_mean_fast` | the tracers at the cell faces, for the transport |
| `ocean_tracer_face_flux_fast` | each horizontal tracer face flux, computed once |
| `ocean_tracer_div_w_fast` | the flux divergence and the vertical velocity |
| `ocean_tracer_vert_mix_fast` | the vertical tracer step (advection, mixing, frazil) |
| `ocean_polar_filter_vel_band_fast` | the polar filter of the velocities, on the filtered rows only |
| `ocean_polar_filter_tracers_band_fast` | the polar filter of the tracers, on the filtered rows only |
| `ocean_polar_copy_band_fast` | the copies of the polar filter's rows |

The whole step runs from fixed buffers as two CUDA graphs that alternate (state A to state B,
then B to A), so a run makes no array and Python launches one graph a step. The equation of
state, the ice transport and thermodynamics, the barotropic reconciliation, the coupler and the
air are the reference kernels inside the same graphs.

Where the reference kernels run instead:

- **Strict numerics** (`--strict`, Python `strict=True`): takes the reference kernels by itself,
  and the command line says so in one line on stderr (the proof mode keeps their order of
  operations). Asking for the fast path with it (`GPUWM_OCEAN_FAST=1`, `fast=True`) is refused
  by name, exit 2.
- **The smoothed model** (`--smooth-forward`): takes the reference kernels' smoothed variants by
  itself, and says so in one line; asking for the fast path with it is refused by name, exit 2.
- **The derivatives:** a recorded run (`run(..., record=True)`) always runs the reference
  kernels, and `adjoint-test`, `sensitivity`, the finite-difference worker and the checkpointed
  adjoint's recomputed steps run them whatever the switch says, so the tangent-linear and
  adjoint stay the derivative of the forward they record, and the adjoint is the transpose of
  that tangent-linear (adjoint-test's receipt names the fast path as not used). The fused
  kernels have no tangent-linear or adjoint of their own: a gradient is that of the reference
  kernels' forecast, which the default forecast matches to round-off.
- **The coupling interface** (`gpuwm_ocean.coupling`): a host atmosphere's steps run the
  reference kernels.
- In Python, the arrays a fast run hands to `every(i, state, fluxes)` are its own buffers,
  overwritten by the next step: read or copy them before the callback returns. A field of the
  state changed in place there (the air's held pressure, radiation and precipitation included)
  is what the next step starts from, as with the reference kernels.

Named parameters (`--param`, `--tuned`) and river runoff work with it: the parameters of the
kernels it replaces reach the fused kernels, and the rivers follow `set_date` during a run
(tests/test_fast_forward.py).

## The stand-in atmosphere

A real case runs the **analysed air** by default since 0.1.2: NOAA GFS near-surface air every 6
hours through the run, prescribed (docs/ocean.md, "The air"). The stand-in below is the air of
the idealized grids, of `adjoint-test` and `sensitivity`, and of a real case run with
`--air standin` (Python `CoupledOceanIce.real(case, air="standin")`); the three `air_relax_*`
parameters act on it only.

The stand-in is not an atmosphere model: one level of air per cell
of a mesh, whose temperature, humidity and wind take the surface fluxes, mix with neighbours,
and are pulled back to fixed target fields (the idealized grids' analytic fields, or the GFS
start for a real case). Shortwave, longwave, precipitation and pressure are held at their
starting values through a run. How hard the air is pulled is three of the parameters below.
Through the bulk formula the pull also holds the sea-surface temperature and the ice near the
targets on mixed-layer time scales. To drive the ocean with a real atmosphere, use the
coupling interface (docs/coupling.md).

## Named model parameters

`gpuwm-ocean params` prints this table. The default is the released value. The `tuned` value
is what a later revision of the source this model was written from used together with a
seasonal analytic forcing, to bring a one-year run on the idealized globe to a small heat
uptake. It is recorded so it can be tried, **not recommended**: no run in this package
apportions what each change does, none is judged against observations, and the seasonal
forcing they were tuned with is not part of this package.

| Name | Default | Tuned | Unit | Kernel | Meaning |
|---|---|---|---|---|---|
| `ice_strength_cp` | 20 | 15 | 1 | seaice_evp_stress | C in the ice strength P = P* h exp(-C (1 - A)) (Hibler 1979) |
| `lateral_melt_coef` | 1.67e-8 | 2.5e-8 | K-1 s-1 | seaice_thermo_multilayer | lateral melt per kelvin above freezing; default (pi / D_floe) 1.6e-6, D_floe = 300 m |
| `kpp_bg_viscosity` | 1e-4 | 2e-4 | m2 s-1 | ocean_kpp | background vertical viscosity |
| `visc_cfl` | 0.025 | 0.025 | 1 | ocean_baroclinic_mom | Ah <= visc_cfl dx^2 / dt (stability cap; lowers Ah near the poles) |
| `air_relax_T_days` | 2.5 | 0.5 | day | slab_atm | pull of the stand-in's air temperature to its target |
| `air_relax_q_days` | 2.0 | 0.25 | day | slab_atm | pull of the stand-in's humidity |
| `air_relax_uv_days` | 1.5 | 0.25 | day | slab_atm | pull of the stand-in's wind |

The horizontal viscosity `Ah` and diffusivity `kappa_h` were already arguments of the model
(`CoupledOceanIce(..., Ah=, kappa_h=)`; 5,000 and 500 m2/s on the idealized grids, 400 and 120
on real ones).

How it works: each parameter is a compile-time constant of one kernel (`#define`, default
written in the kernel). The runtime passes `-D<macro>=<value>` to NVRTC only for a value that
differs from the default, so a model at every default compiles the released tokens. The
tangent-linear and adjoint kernels are compiled with the same definitions, so they remain the
derivative of the forward that ran (`adjoint-test --tuned` checks it).

```
gpuwm-ocean run --grid idealized-5deg --days 30 --out tuned5 --maps --tuned
gpuwm-ocean run --case case1 --days 10 --out r1 --param air_relax_T_days=1 --param ice_strength_cp=17.5
```
```python
from gpuwm_ocean.model import CoupledOceanIce
m = CoupledOceanIce.idealized("idealized-5deg", params={"ice_strength_cp": 15.0})
```

## Smoothed kernels for the derivative

Three forecast kernels have a smoothed copy in `gpuwm_ocean/kernels/smooth/`, each with its own
generated tangent-linear and adjoint. Their switches are continuous, so their derivatives stay
useful over a wider range of perturbation:

| Family | Kernel(s) | What the copy changes |
|---|---|---|
| `kpp` | ocean_kpp_mixing | boundary-layer depth as a survival integral over the bulk Richardson number (width 0.08) instead of its first crossing; tanh blends and smooth minima for the Ekman and Monin-Obukhov caps and the velocity scales; Richardson regularisers 1e-4 (bulk) and 1e-6 (gradient) |
| `limiter` | ocean_tracer_adv_horiz (and the unchanged vertical kernel of the same file) | a smooth van Leer limiter with dc^2 + 1e-4 instead of the monotonized-central limiter; it falls to first-order upwind where neighbour differences are under about 0.01 K or psu |
| `ice_ramps` | seaice_thermo_multilayer | p=4 smooth snow-melt minimum; C2 ramps x^3/(x^2+w^2) for lateral melt, frazil uptake and melt-only area loss, exactly zero on the far side |

`--regularise FAMILIES` makes the tangent-linear and adjoint use the smoothed copies'
derivatives at the inputs the forecast kernels really saw. **The forecast is untouched, byte
for byte.** The gradient is then the derivative of a nearby smooth model, not of the forecast:
that is its scope. Its transpose identity (G2) and repeatability (G4) hold as for the default;
finite differences of the forecast (G3) measure how close it is and do not gate it. The ramped
frazil uptake has a derivative well under 1 at small frazil rates, so along the frazil direction
the `ice_ramps` gradient can differ from the forecast's.

**`kpp` alone is refused by name** (`regularise=("kpp",)` without `smooth_forward` raises, and
the command exits): the smoothed KPP's boundary-layer depth differs from the forecast's at the
same inputs, so its derivative describes a different mixing regime. It stays available inside
the smoothed model (`--smooth-forward`).

`--smooth-forward` (with `--regularise`) also runs the smoothed copies in the forecast. Forward
and derivative are then one model again and every check gates as usual, but **the forecast
changes**, and the smoothed copies carry their own scope: the limiter adds numerical
diffusion in weak gradients, and at small frazil rates the frazil ramp gives the ice less heat
than the ocean released.

The window over which any of these gradients follows the model is not extended to days by the
smoothing; docs/adjoint.md gives the measured windows for the default.

## River runoff

Experimental, **off by default**. A river table gives one row per river: its mouth and its mean
flow at the mouth for each calendar month (m3/s), with the row's source. The package ships one,
`dai2017` (`gpuwm_ocean/data/rivers-dai2017.tsv`): the rivers of the Dai and Trenberth Global
River Flow and Continental Discharge Dataset (NSF NCAR GDEX d551000, doi:10.5065/D6V69H1T;
Creative Commons Attribution 4.0, credited in NOTICE). Each flow is the gauge's monthly mean over
the latest 30 years with data, times the source's mouth-to-gauge ratio. Of its 921 rivers, 27 are
tributaries the source lists with their confluence as their mouth (the Tapajos into the Amazon,
the Ottawa into the St Lawrence); their larger river's mouth flow already holds them, so they are
marked (`joins`) and left out. The other 894 carry 26,800 km3/yr, about 72 % of the world's
continental discharge (37,300 km3/yr in Dai and Trenberth 2002); coasts no gauged river drains
are not in it. `tools/make_rivers.py` rebuilds the table from the source file. Another table
with the same columns is named by its path.

```
gpuwm-ocean init --date 2026-11-08 --res 1 --ocean-only --start rtofs --runoff dai2017 --out case
gpuwm-ocean run --case case --days 15 --out run            # with the rivers
gpuwm-ocean run --case case --runoff off --days 15 --out run0
```

In Python, `CoupledOceanIce.real(case, runoff=...)`: `"case"` (the default: as the case was
built), `False` or `"off"`, or a table's name or path; `model.set_date(when)` takes the rivers'
flow at a date (each month's value at mid-month, linear between; `run` and `real` move it daily,
a host atmosphere calls it as its run goes; otherwise it stays at the case's start date).

**Placement** (`gpuwm_ocean.rivers.place`). A river's mouth goes to the nearest wet cell centre; a
mouth more than 400 km from every wet cell (a sea the grid does not hold) is left out and listed in
the case's `runoff.json`. Its water is spread over the wet cells joined to that cell by open faces,
nearest first: every one within 100 km, then more until the river adds at most 1e-5 m/s (0.86 m a
day) to a cell in its largest month, at one rate over all of them. On the 1 degree grid of grid
program 10, 883 rivers are placed (26,342 km3/yr) and 11 left out (427 km3/yr, Amazon
tributaries the source lists far inland, the Xingu the largest).

**In the model.** The rivers' rate joins the surface freshwater flux, which is a volume flux
(docs/ocean.md): the sea level rises by it, the water enters through the top of the column with
no salt (the sea is diluted, its salt kept) at the step's sea-surface temperature (the table gives
no river temperatures), an enclosed sea's surplus leaves through its strait, and the KPP boundary
layer feels its buoyancy. No kernel is added: with the rivers off nothing in the step changes.

**With a host atmosphere** (docs/coupling.md): the host should then stop routing its own land
outflow into the ocean's fresh water (the rivers would be counted twice), and set the rivers' date.

## Refused by name

- **float32** (`--precision fp32`): refused, exit 2, because its salt budget does not close: in
  float32 the vertical tracer solve gains salt. The later source's salinity-anomaly solve and
  column fixer reduce the vertical-step drift, but its horizontal step still loses salt, so the
  budget still does not close. That anomaly solve exists only for float32 and is not folded.
- **The later source's hand-written fast adjoint** and its fused subcycle launchers: they
  differentiate the later source's smoothed forward, not this package's kernels.
- **The seasonal analytic forcing** the tuned values came with: a hand-fit climatology written
  to reach a target annual heat uptake. The stand-in's targets stay the fixed analytic fields
  (idealized) or the GFS start (real).
- **The later source's coastal stress change** in the ice momentum (zero normal gradient instead
  of zero stress at the coast): its effect was never isolated; not folded.
- **The tracer limiter change as a forecast default, the KPP smoothing as a forecast default,
  and the viscosity-cap change as a default**: each changes the forecast; each is here only as
  an opt-in.
- **`GPUWM_OCEAN_FAST=1` with `--strict` or `--smooth-forward`**: refused, exit 2, with the
  reason (above); either alone takes the reference kernels.

## Proofs

**Forecast untouched with the opt-ins off.** A model at every default compiles with no `-D`
option of its own (`-std=c++17 -DREAL_T=double -DOCN_MAX_NZ=<levels>`, the release's options;
tests/test_params.py), and `--regularise` alone changes only the tangent-linear and adjoint.
With the rivers off no runoff operation runs and the forecast is the same
(tests/test_river_runoff.py). With `GPUWM_OCEAN_FAST=0` no fast kernel is compiled and no
graph is made (tests/test_fast_forward.py). `--tuned` and `--smooth-forward` change the forecast,
as they should; the fast forward path, the default, differs from the reference kernels at
round-off (above).

**Derivatives of each opt-in.** `gpuwm-ocean adjoint-test` judges the opt-ins it is given
(`--param`, `--tuned`, `--regularise`, `--smooth-forward`, `--mixing held`, `--frazil held`)
with the same checks as the default (docs/adjoint.md). For `--regularise` without
`--smooth-forward`, G3 measures how close the gradient is to the forecast's and does not gate it.

**Coupling interface** (docs/coupling.md): the remap conserves heat-, freshwater- and salt-like
fields both ways; what the ocean took and what the atmosphere was handed back agree at every
step; and the interface driven by the stand-in's own air reproduces the stand-alone step byte
for byte (tests/test_coupling.py).

**The one command** (`gpuwm-ocean real --date 2026-11-08 --res 1 --days 30`) fetches the data,
builds the case, runs 2,880 steps and writes maps at days 0, 10, 20 and 30. What its maps
showed on 26 Nov 2026 (commit 0c4608c, default model, stand-in atmosphere): it stays finite and
the patterns hold, but the area-mean SST rises from 18.88 to 21.09 C in 30 days and the ice
area falls to 10.93 million km2 (the stand-in's heat input; docs/ocean.md); an equatorial
Pacific jet over 1 m/s and grid-scale speckle in the Indonesian seas.

**River runoff** (1 degree, the RTOFS start of 2026-11-08, `--runoff dai2017`, the ocean alone
under the stand-in air; measured on 27 Nov 2026 at commit 24cbe65, grid program 5, on a 24 GB
sm_89 card).

- Off is the release: a case built without `--runoff`, and one built with it and run with
  `--runoff off`, give the same end state byte for byte, at 1 degree and at 5 degrees.
- Books with the rivers: heat closes to 3e-11 W/m2 and salt to 1e-16. The Black Sea's budget,
  rivers + precipitation - evaporation = net Bosporus outflow + storage change, closes to
  0.03 m3/s over 15 days and 0.6 m3/s over 180. The stand-in air gets the Black Sea's
  precipitation minus evaporation wrong in sign, so these runs judge the bookkeeping and the
  strait's direction, not the size: over 180 days the Bosporus flows out, 10,165 m3/s mean
  with the rivers against 5,212 without.
- Derivatives: `adjoint-test --release` on the idealized 5-degree grid, with the rivers and
  without: every check true, `release_rule` true. The card suite: 30 passed.
