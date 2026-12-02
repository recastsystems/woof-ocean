# gpuwm-ocean: the coupling interface

`gpuwm_ocean.coupling` is how an atmosphere model drives the ocean and sea ice in place of the
stand-in atmosphere. Experimental. **Interface version 1**: the names, units, signs and the
conservation statement here do not change without a new `INTERFACE_VERSION`.

One host drives the ocean through this interface today: ArWen Global (`gpuwm-global`, whose
`[ocean]` extra installs this package). Its docs/ARWEN_GLOBAL_COUPLED_OCEAN.md has the coupled
commands at 1 and 0.25 degree; the 0.25 degree day from the RTOFS analysis, measured on a 16 GB
card on 2026-12-01 with a T127 atmosphere, is:

```
gpuwm-ocean fetch --date 2026-11-08 --ocean-only --analysis rtofs
gpuwm-ocean init --date 2026-11-08 --res 0.25 --ocean-only --start rtofs --out cases/ocean-q
gpuwm-global run CONFIG.toml --coupled-ocean cases/ocean-q --latitude-bands 8 --host-spill off --outdir out/coupled-q
```

## The exchange

```python
import gpuwm_ocean.coupling as C
from gpuwm_ocean.model import CoupledOceanIce

ocean = CoupledOceanIce.real("case1")                     # or .idealized("idealized-5deg")
cells = C.air_cells(lat_deg, lon_deg, area_m2)            # the atmosphere's cells, any mesh
# (C.latlon_cells(dlat) for a regular grid; a gpuwm_ocean.mesh dict for a Voronoi mesh)
cpl = C.OceanCoupler(ocean, cells)
state = ocean.initial_state()

for each coupling step:
    sfc = cpl.surface(state)                  # sst (K), ice_frac, wet_area_m2 on the air cells
    ...the atmosphere steps, using sfc...
    state, ex = cpl.step(state, imports, open_water=None)
    ...the atmosphere applies ex (fluxes the surface took, on its own cells)...
```

What the stand-in atmosphere was standing in for, and what replaces it through this interface:
the lowest-level air temperature, humidity and wind (the stand-in's one level, pulled to fixed
targets), the surface pressure, the downward shortwave and longwave and the precipitation (held
at their starting values by the stand-in) become the outside atmosphere's own fields, every
step; with `open_water`, the open-water stress, heat and freshwater fluxes become the outside
atmosphere's own surface-layer fluxes instead of the package's bulk formula. The ice's surface
energy balance, the ice-ocean exchange and the ocean are the package's in every case.

One `step` advances the ocean and ice by the model's `dt` (900 s on real cases, or the largest
offered step under the grid's step limit where 900 s is over it, as at 0.25 degree; 1,800 s on
the idealized grids). The stand-in atmosphere is not stepped; `state["air"]` is carried unchanged.

### Imports (on the air cells, shape `(n_air,)`, float64)

| Name | Unit | |
|---|---|---|
| `T_atm` | K | air temperature at the lowest level |
| `q_atm` | kg/kg | specific humidity at the lowest level |
| `u_atm`, `v_atm` | m/s | eastward, northward wind at the lowest level |
| `p_atm` | Pa | surface pressure |
| `swdn_atm` | W/m2 | downward shortwave at the surface |
| `lwdn_atm` | W/m2 | downward longwave at the surface |
| `precip_atm` | kg/m2/s | precipitation (falls as snow on ice where the air is below freezing) |

### Optional open-water fluxes (on the air cells, per unit area of open water)

If the atmosphere computes its own surface fluxes over open water, pass all of these as
`open_water`; they replace the bulk formula's open-water fluxes. Positive into the ocean unless
named `_up`.

| Name | Unit | |
|---|---|---|
| `tau_x`, `tau_y` | N/m2 | wind stress on open water |
| `q_sw_net` | W/m2 | net shortwave into the ocean |
| `q_ns_net` | W/m2 | net non-solar heat into the ocean: net longwave + sensible + latent |
| `fw_net` | kg/m2/s | precipitation minus evaporation |
| `sh_up`, `lh_up` | W/m2 | sensible and latent heat upward (only for the composite exports) |

Over ice the ice model always computes its own surface energy balance from the imports.
Without `open_water`, the bulk formula (Large and Yeager 2004) computes the open-water fluxes
from the imports and the sea-surface state.

### Exports (on the air cells; means over each cell's wet area)

| Name | Unit | |
|---|---|---|
| `T_sfc` | K | surface temperature, open water and ice by fraction |
| `albedo` | 1 | surface albedo, open water and ice by fraction |
| `sh_up`, `lh_up` | W/m2 | sensible and latent heat to the air |
| `tau_x`, `tau_y` | N/m2 | stress the ocean took (open water and under ice) |
| `q_heat_ocean` | W/m2 | net heat into the ocean (solar + non-solar + ice-ocean) |
| `fw_ocean` | kg/m2/s | freshwater into the ocean (including melt and freezing) |
| `salt_ocean` | psu m/s | salt into the ocean (brine) |
| `sst` | K | sea-surface temperature after the step |
| `ice_frac` | 1 | ice concentration after the step |
| `wet_area_m2` | m2 | the area each air cell shares with the ocean grid |

### For a host model: fields and a state as named arrays (revision 1)

`INTERFACE_REVISION = 1` adds, inside interface version 1 and changing nothing above:

- `cpl.fields(state)`: the ocean and ice on the air cells (wet-area means): `sst` (K),
  `ice_frac`, `ice_thick` (m: remapped ice volume over remapped concentration, 0 below a
  concentration of 1e-3), `ssh` (m), `u`, `v` (m/s, top level), `hbl` (m) and `wet_area_m2`.
  It reads the state and steps nothing, so a host can show the surface and write it out
  between coupling steps.
- `C.flat_state(state)`: the state as named arrays (`"ocean/T"`, `"ice/ice_conc"`,
  `"air/T_atm"`, ..., `"q_frazil"`; the state's own arrays, no copy), for a host's checkpoint;
  `C.state_from_flat(model, arrays)` gives the state back (float64, on the card) and names any
  missing or misshapen array. A run restarted from these arrays continues byte for byte
  (`tests/test_coupling.py`).

A host checks `C.INTERFACE_VERSION == 1` and `getattr(C, "INTERFACE_REVISION", 0) >= 1`.

### Over sea ice: the host's own surface fluxes (revision 2)

`INTERFACE_REVISION = 2` adds, inside interface version 1 and changing nothing above, an optional
`over_ice` argument to `cpl.step(..., over_ice=...)`: the host atmosphere's fluxes over the ice, per
unit area of ice, on the air cells. It holds `q_sfc_net` (the net downward surface flux at the
reference skin temperature `tsfc_ref`), `dq_dt` (its sensitivity, `-dQ/dT`, positive), `tsfc_ref`,
`sublim` (upward), `rain` and `snow` (onto the ice), `sh_up`, `lh_up` and `albedo`, and optionally
`tau_x` and `tau_y`. The sea ice then solves one surface balance with these fluxes. A missing name is
refused by name; a host that passes no `over_ice` gets the revision-1 behaviour. A host that uses it
checks `getattr(C, "INTERFACE_REVISION", 0) >= 2`.

## Conservation

Every exchange goes through one remap: a sampled overlap of the ocean grid and the air cells
(each wet ocean cell cut into ns x ns equal-area samples, each sample given to the nearest air
cell centre; built by the shipped `gpuwm-ocean-remap` program and cached by the sha256 of its
inputs). Air to ocean, rows are area fractions, so a constant stays constant. Ocean to air,
rows are shared area over the air cell's wet area. For every field F:

    sum over wet ocean cells of A_o * F_o  ==  sum over air cells of wet_area_m2 * F_air

to rounding in float64, both ways. **The atmosphere must weight exports by `wet_area_m2`, not by
its whole cell area**: then the heat, freshwater and salt it hands over or takes back are
exactly what the ocean took. Over a cell that is part land, the export is the mean over the
wet part; the land part is the atmosphere's own business.

The geometry is sampled, not the exact polygon overlap: a cell's `wet_area_m2` is the sum of
the samples that fell in it, so it differs from the true overlap by the sampling (about 1/ns^2
of a cell at the edges). Conservation holds exactly for the sampled areas, which are the ones
both sides use.

`tests/test_coupling.py` checks, in float64:
- both directions for heat-, freshwater- and salt-like fields on a 2.5-degree
  latitude-longitude atmosphere and on an icosahedral one (CPU);
- on a card, one coupled step through the interface, with and without `open_water`: the
  integrals of the heat, freshwater, salt, stress and sensible heat the ocean took equal those
  of the exports;
- on a card, the interface driven by the stand-in's own air on the stand-in's mesh reproduces
  the stand-alone step byte for byte (the interface is the same model).

## Derivatives

Experimental. Coupled steps are recorded through the coupler itself, and the coupler gives
their tangent-linear, adjoint and checkpointed adjoint with respect to the starting ocean and
ice state and to **every step's imports and open-water fluxes**:

| Call | What it does |
|---|---|
| `rec = cpl.recording()`, then `cpl.step(state, imports, open_water, record=rec)` | appends one step to a recording (each step must start from the recording's last end state) |
| `state, rec = cpl.run(state, forcing, steps, record=True)` | `steps` recorded steps; `forcing[i]` (or `forcing(i, state)`) is step i's `imports` or `(imports, open_water)` |
| `cpl.adjoint(rec, seed, seed_exports)` | gradient of `sum(seed * end state) + sum over steps of sum(seed_exports[i][name] * exports[name])` |
| `cpl.tangent(rec, direction, d_imports, d_open_water)` | tangent of the end state (`.end`) and of every step's exports (`.exports[i]`) |
| `cpl.adjoint_checkpointed(start, forcing, steps, slots=..., seed_fn=..., seed_exports_fn=...)` | the same gradient keeping at most `slots` states (fewest forward steps, `gpuwm.ad.revolve`); each step recorded and reversed on its own |

The gradient (`CoupledGradient`) holds `start` (state layout), `imports[i][name]` and
`open_water[i][name]` (step i, by the import's name, shape `(n_air,)`), and `of(array)`: the
gradient with respect to an array the caller passed, found by that array itself, in its own
shape (NumPy if it was NumPy), summed over every step and name it was passed as. A recorded
step copies each import, so the recording never depends on the caller's array staying
unchanged, and reshaping or converting an import does not lose its gradient. Recording
changes no result: a recorded run and an unrecorded one are equal byte for byte.
All three derivative calls take `mixing=` and `frazil=` (`"exact"`, the default, or
`"held"`, the approximate linearization of docs/adjoint.md); the two adjoints also take `scatter=`.

```python
import cupy as cp
import gpuwm_ocean.coupling as C
from gpuwm_ocean.model import CoupledOceanIce

ocean = CoupledOceanIce.idealized("idealized-5deg")
cpl = C.OceanCoupler(ocean, C.latlon_cells(3.0, 3.75))   # a 3 x 3.75 degree atmosphere
n, lat = cpl.n_air, cp.asarray(cpl.cells["lat"])
imports = {"T_atm": 299.0 - 44.0 * cp.sin(lat) ** 2, "q_atm": 0.016 * cp.cos(lat) ** 2 + 8e-4,
           "u_atm": 5.0 * cp.cos(lat), "v_atm": cp.zeros(n), "p_atm": cp.full(n, 101325.0),
           "swdn_atm": 200.0 * cp.cos(lat) ** 2 + 20.0, "lwdn_atm": 300.0 * cp.cos(lat) + 150.0,
           "precip_atm": cp.full(n, 2e-5)}
start = ocean.initial_state()
forcing = [imports] * 4                                    # the same air for 4 steps
end, rec = cpl.run(start, forcing, 4, record=True)
w = cpl.wet_area_m2 / cpl.wet_area_m2.sum()                # J = area-mean SST after step 4
g = cpl.adjoint(rec, seed_exports={3: {"sst": w}}, scatter="deterministic")
dJ_dT0 = g.start["ocean"]["T"]                             # with respect to the start
dJ_dTair_1 = g.imports[0]["T_atm"]                         # step 1's T_atm, by name
dJ_dTair = g.of(imports["T_atm"])                          # the caller's array: all 4 steps
gc, stats = cpl.adjoint_checkpointed(start, forcing, 4, slots=2, scatter="deterministic",
                                     seed_exports_fn=lambda i, ex: {"sst": w} if i == 3 else None)
# gc equals g byte for byte; stats["forward_steps"] == stats["optimal"]
```

`tests/test_coupling.py` runs this example as written, and runs the checks of
`gpuwm_ocean.ad.coupled_checks` on the idealized grid against a 3 x 3.75 degree and an
icosahedral level-3 atmosphere (and on a real case directory named by
`GPUWM_OCEAN_TEST_CASE`, against 0.9375 x 1.25 degree and icosahedral level-6 atmospheres):
the dot test over 1 step and over the window with both sides non-zero, exact and held
linearizations (`mixing="held"`, `frazil="held"`: docs/adjoint.md); the Taylor test through
the coupler; the adjoint repeated (0 bytes) and a zero seed (zero out); the checkpointed
adjoint against the stored one (0 bytes, with `scatter="deterministic"`); and every import's
gradient found by the caller's array, passed reshaped and as NumPy. The measured numbers on
the real 1 and 0.25 degree oceans are in docs/adjoint.md.

What the derivative is not: the atmosphere's response. Each step's imports are inputs; the
gradient with respect to them is what the atmosphere's own adjoint continues from. A
two-way coupled adjoint runs step by step backwards: record one step, seed its end state and
its exports (the exports' `sst`, `ice_frac`, `T_sfc` and `albedo` are the surface the air sees
next step), take the gradients on its start and imports, and hand the imports' gradient to the
atmosphere's adjoint for that step. The stand-in atmosphere (`model.run`, `model.adjoint`) is
not part of a coupled recording.

## Scope

- One ocean, one atmosphere, same step. The atmosphere sub-cycles or averages on its side.
- The ocean model's own interior budgets are documented in docs/ocean.md; this page is about
  the exchange only.
- No land: precipitation over land reaches the ocean only through the host (which may route its
  own land outflow into the open-water fresh water it hands over, as a virtual salt flux), or
  through this package's experimental river runoff (docs/options.md, "River runoff"; off by
  default): a case built with `gpuwm-ocean init --runoff dai2017`, or `CoupledOceanIce.real(case,
  runoff="dai2017")`, brings the rivers' climatological monthly flow into the ocean as volume. With
  it on, the host should not also route its land outflow to the ocean (the rivers would be counted
  twice) and should call `model.set_date(valid_time)` as the run goes (the rivers' month; without it
  they stay at the case's start date).
