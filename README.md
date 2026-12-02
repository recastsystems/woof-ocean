# gpuwm-ocean

An experimental, differentiable ocean and sea-ice model that runs on the GPU. The model is
written from published papers and is not bitwise to MOM6, CICE or any other model. It has
three parts:

- a hydrostatic, Boussinesq ocean on terrain-following levels (z* for the tracers, so heat and
  salt are conserved; a linear free surface for momentum), no momentum advection and K-profile
  mixing;
- elastic-viscous-plastic sea ice on a collocated grid, with a four-layer column;
- bulk air-sea and air-ice fluxes, with sampled conservative remapping.

A stand-in atmosphere drives it: a single-level air slab that relaxes to fixed targets. It is
not an atmosphere model; an outside atmosphere can replace it through the coupling interface
(docs/coupling.md). The model runs in float64 on one CUDA card. Its tangent-linear and adjoint are
generated from its own kernels by gpuwm's `cuda-ad-gen`, and they are checked against finite
differences of the model itself.

**It has not been judged against observations, and it is not a forecast model.** docs/ocean.md
says what it does and does not do.

```
pip install "recast-woof-ocean[gpu-cu13,maps]"
gpuwm-ocean run --grid idealized-5deg --days 2 --out run5 --maps
gpuwm-ocean adjoint-test --grid idealized-5deg
gpuwm-ocean sensitivity --grid idealized-5deg --steps 6 --spinup-steps 1440 \
    --response sst:35,60,300,350 --out sens5
```

`sensitivity` checks every map against finite differences of the forward model, at its
largest values, at the values outside the response box that can be seen on the map, and along
the whole gradient, and refuses a map the check refutes (exit 3, no map drawn). Over longer
windows the tangent-linear model can grow far faster than the model's own response, and the
check then refutes the map; `--mixing held` (approximate: the mixing held at the run's values
in the derivative) is the option for longer windows. docs/adjoint-guide.md has the table of
windows; docs/adjoint.md has the measurements.

For real-Earth cases, add the `[real]` extra (netCDF4, pygrib). One command fetches the public
inputs, builds the case, runs it and draws maps every 10 days:

```
gpuwm-ocean real --date 2026-11-08 --res 1 --days 30 --out month1
```

(or step by step: `gpuwm-ocean fetch`, `gpuwm-ocean init`, `gpuwm-ocean run --case`). NOAA data are downloaded only when a command asks for them; none is bundled (see
NOTICE).

- docs/install.md: what it needs, installing from a wheel or from source, checking an
  installation, a machine with no network.
- docs/grids-and-start.md: the grids, how a real-Earth grid and start are made from public
  data, the layout of a case's files, and how to supply a different start.
- docs/ocean.md: the model as built, its grids, how it behaves, the front door.
- docs/adjoint-guide.md: taking a gradient: exact or held mixing, which windows hold, how a
  map is checked, the Python calls, memory and checkpoints.
- docs/adjoint.md: what is differentiated, the checks and their results, and the limits.
- docs/options.md: experimental opt-ins, all off by default: named model parameters,
  smoothed kernels for the derivative, and what is refused by name (float32).
- docs/coupling.md: the coupling interface for an outside atmosphere (fluxes in, state out,
  one conservative remap).

Wheels are published for Linux x86-64 (glibc 2.28 or newer) and Windows x86-64, for Python 3.11
or newer; it needs one NVIDIA CUDA card and gpuwm 3.0.8 or a later 3.0 release (pip installs it).

Licence: Apache-2.0 (LICENSE, NOTICE, THIRD-PARTY-NOTICES.md).
