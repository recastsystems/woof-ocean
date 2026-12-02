# gpuwm-ocean: experimental opt-ins

Everything on this page is **off by default** and **experimental**. With none of it switched
on, a run is byte for byte the run without these options (checked: "Proofs" below).
Each opt-in states its true scope below. None of them has been judged against observations.

| Opt-in | How to turn it on | What changes |
|---|---|---|
| Named model parameters | `--param NAME=VALUE`, `--tuned`; Python `params={...}` | the forecast, through one constant of one kernel |
| Smoothed derivative | `--regularise limiter,ice_ramps`; Python `regularise=(...)` | the tangent-linear and adjoint only; the forecast is untouched (`kpp` is refused here) |
| Smoothed model | `--regularise kpp,limiter,ice_ramps --smooth-forward`; Python `smooth_forward=True` | the forecast runs the smoothed kernels too, and the derivative is that model's |
| Coupling interface | Python `gpuwm_ocean.coupling.OceanCoupler` | an outside atmosphere replaces the stand-in (docs/coupling.md) |
| Real-Earth month in one command | `gpuwm-ocean real --date YYYY-MM-DD --days 30 --out DIR` | nothing in the model: it fetches, builds, runs and draws |
| River runoff | `gpuwm-ocean init ... --runoff dai2017` (or a table's path); `run --runoff off` for a case built with it; Python `runoff="dai2017"` | the forecast: rivers' monthly flow enters the ocean as fresh water (volume) |

## The stand-in atmosphere

The air above the ocean is a **stand-in**, not an atmosphere model: one level of air per cell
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

## Proofs

**Forecast untouched with the opt-ins off.** A model at every default compiles with no `-D`
option of its own (`-std=c++17 -DREAL_T=double -DOCN_MAX_NZ=<levels>`, the release's options;
tests/test_params.py), and `--regularise` alone changes only the tangent-linear and adjoint.
With the rivers off no runoff operation runs and the forecast is the same
(tests/test_river_runoff.py). `--tuned` and `--smooth-forward` change the forecast, as they
should.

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
