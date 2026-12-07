# gpuwm-ocean: taking a gradient

How to get a gradient out of the model, which linearization and window to use, and how to
know whether the result describes the model. docs/adjoint.md has the checks behind every
statement here.

## In one command

```
gpuwm-ocean sensitivity --grid idealized-5deg --spinup-steps 1440 --steps 6 \
    --response sst:35,60,300,350 --out sens5
```

The derivative tools (`sensitivity`, `adjoint-test`, and Python's recorded runs through them) run
the stand-in air, the air slab, on a real case too: their runs restart from saved states many times,
and the stand-in has no clock, so every restart sees the same air. A real case's default forward
since 0.1.2 runs the analysed air instead (docs/ocean.md, "The air"); `--air analysed` is refused
here by name. A gradient is of the model with the stand-in air.

This runs the model for `--spinup-steps`, then a window of `--steps`, and writes the gradient
of the response at the end of the window with respect to every field at its start:

- `sens5/gradient.npz`: one array per field of the state (`ocean/T`, `ice/ice_conc`,
  `air/T_atm`, ...), each the shape of that field;
- `sens5/sensitivity.json`: the response `J`, timings, and `check`: the finite-difference
  check of the map (below);
- `sens5/dJ_d_ocean_T.png`: the map of the field named by `--wrt` (default `ocean/T`), summed
  over the levels of each column, when the check does not refute it.

Responses are area means over a latitude-longitude box at the end of the window: `sst`,
`sss`, `ice_conc`, `air_T`, or `ocean_heat` (the heat content of the box, in joules), written
`NAME:lat0,lat1,lon0,lon1`. The exit code is 0, or 3 when the check refutes the map or cannot
judge it.

For a real-Earth case give `--case DIR` in place of `--grid` (docs/grids-and-start.md), with
`--spinup-steps 96`: the start is an ocean at rest, and a gradient taken at step 0 is the
gradient of an adjusting ocean.

## Exact or held

| | `--mixing exact` (the default) | `--mixing held` |
|---|---|---|
| What it is | The derivative of the model as it ran: every kernel differentiated, nothing frozen. | **Approximate.** The outputs of the vertical mixing kernel (viscosity, diffusivity, boundary-layer depth, nonlocal transport) are held at the values of the run. No perturbation passes through them; they take no gradient. Every other kernel keeps its exact derivative. The forecast is not touched. |
| Tangent-linear and adjoint | agree to rounding | agree to rounding: the adjoint is the exact transpose of the held tangent-linear |
| Against the model | Describes the model's response only while no perturbation crosses a switch, and while the tangent has not outgrown the response (the table below). | Describes the response of the model with its mixing frozen. Where the mixing carries the sensitivity it is wrong by that much; where the exact tangent has blown up it is the one that still agrees with finite differences. |
| Receipts and maps | | marked `"approximate": true` and titled "[approximate: mixing=held ...]" |

`--frazil held` holds the frazil heat that the ocean hands to the ice the same way; it can be
combined with either.

Why held exists: over more than a few steps the exact tangent-linear grows without bound in
columns where the boundary-layer depth feeds back through frazil ice and brine (docs/adjoint.md
measures a factor of about 2 a step in one such column). The adjoint's value there is then
decided by rounding. In the 48-step example below that one column has held -0.13, -0.0073 and
-0.83 per kelvin in three set-ups (different cards, and two builds of gpuwm's derivative
header; 25-26 Nov 2026, before 0.1.0's final model changes), where finite differences of the
model give +7e-6.

## The window table

Idealized 5-degree grid after a 30-day spin-up; response: the mean sea-surface temperature of
the box 35-60 N, 300-350 E; map: `ocean/T`. "Checked" is the door's own check (next
section). One step is 30 minutes. Measured on a candidate build of 26 Nov 2026 (scope below the
table); the release build's 6-step result follows it.

| Window | `exact` | `held` |
|---|---|---|
| 6 steps (3 h) | **confirmed.** Largest values 0.0235 per K; the three checked cells agree with finite differences to four digits at all four sizes; along the gradient 0.06541 against 0.06541 at three sizes (35 % off at the largest size, 1e-3 K: the model's own switches) | not needed |
| 12 steps (6 h) | **confirmed.** Along the gradient 0.07737 against 0.07736 to 0.07737 | not needed |
| 24 steps (12 h) | **confirmed.** Along the gradient 0.05303 against 0.05302 to 0.05303; three cells outside the box agree to four digits | not needed |
| 48 steps (24 h) | **refuted.** One column outside the box (70.6 N, 292.5 E) holds -0.83 per K against +7e-6; along the gradient 0.0751 against 0.0033 | **confirmed.** Along the gradient 0.07802 against 0.07790; the three largest cells within 2.5 %; that column holds +7.1e-6 |

For the real 1-degree case, docs/adjoint.md ("Held mixing") compares the two linearizations
over longer windows.

Scope: a 0.1.0 candidate wheel of 26 Nov 2026, before the final model changes, on gpuwm 3.0.7;
float64, default numerics, atomic scatter; one 24 GB sm_89 card shared with other work.
The commands are the one above with `--steps 6|12|24|48` and, for the last cell,
`--mixing held`. Each took 7 to 32 s, compiling included. The same five commands on a 96 GB sm_120 card gave the same five outcomes, and the same values to four digits in
every checked cell but the growing column: there the 48-step `exact` value was -0.0073 per K,
the map was refuted at that column, and the direction along the whole gradient held (0.0394
against 0.0393).

On the release build (gpuwm 3.0.8, a 16 GB sm_120 card, 1 Dec 2026) the 6-step command is
**confirmed**: largest values 0.0235 per K, the three checked cells agree to four digits at all
four sizes, and along the gradient 0.07115 against 0.07114 to 0.07115; the door states the map linear
within 2 % for perturbations up to 1e-3 K.

The real-Earth case (2026-11-08 at 1 degree, after 96 steps; the same response and map; one
step is 15 minutes), on the release build (gpuwm 3.0.8, a 16 GB sm_120 card, 1 Dec 2026):

| Window | `exact` | `held` |
|---|---|---|
| 3 steps (45 min) | **confirmed.** The three largest cells agree to four digits at the two smallest sizes; along the gradient 0.010542 against 0.010542 at the sizes below the model's switches. Linear within 2 % for perturbations up to 1e-6 K | |
| 6 steps (1.5 h) | | **confirmed.** The three largest cells within 0.4 % and one outside the box within 1.3 %; along the gradient 0.0375 against 0.0361 (4 % off). Linear within 5 % for perturbations up to 1e-5 K |

Read it as a rule of thumb, not a law:

- **Up to 6 steps, use `exact` on the 5-degree grid.** It is the window every release check is
  run over. On the real 1-degree grid the door confirms `exact` over 3 steps and `held` over 6.
- **Past 6 steps, let the door decide.** `exact` held to 24 steps here; whether it holds
  depends on whether the window's gradient reaches a column whose tangent grows.
- **When `exact` is refuted, try `held`** and let the same check judge it. It is not
  automatically better: it is another linearization, right where the mixing does not carry
  the answer.
- **The table is for this grid and this response.** On a real-Earth grid the model crosses
  mixing switches at smaller perturbations (above: linear up to 1e-3 K on the 5-degree grid,
  1e-6 K on the real 1-degree case), so expect shorter usable windows there, and read the
  check.

## How the door checks a map

After the adjoint, `sensitivity` runs the forward model again with central differences at
four sizes (1e-2 to 1e-5 of the field's scale: 0.1 K for ocean temperature), in three kinds
of direction:

1. each of the map's `--check-cells` (default 3) largest values, one column at a time;
2. each of the largest values **outside the response box** that can be seen on the map (at
   least 1 % of the map's largest value), up to `--check-cells` of them;
3. along the whole gradient of the mapped field.

A size whose perturbation crosses a counted mixing or frazil switch, on either side, is not
judged. A value holds when the difference agrees with the adjoint within the band (2 % for an
`exact` map, 5 % for a `held` one) at two consecutive judged sizes whose change in the response
is above the float64 floor (1e-13 of the response). When the four sizes do not hold it, the
check tries smaller sizes while their change in the response stays well above that floor.
`check.outcome` is `confirmed`, `refuted` (any checked value fails), `not judgeable` (a value
with every size switched, or none above the floor), or `not judged` (every change under the
floor). `check.items` lists each checked value with the adjoint's number and the difference at
each size, and `linear_map_holds` states the perturbation size below which the map holds. A
refuted or unjudgeable map is not drawn; `gradient.npz` is still written.

What the check does not cover: values under 1 % of the map's largest are not checked one by
one (the direction along the whole gradient covers them only in sum), and only the mapped
field is checked, not the gradients of the other fields in `gradient.npz`. To check another
field, run again with `--wrt`; to check more values, raise `--check-cells`.

The second kind of direction is there because the first alone let a wrong map through: in
one set-up the column of the 48-step example held -0.0073, a wrong value plain on the map but
smaller than the three largest in the box, and the map was confirmed and drawn.

## From Python

```python
import cupy as cp
from gpuwm_ocean import CoupledOceanIce

m = CoupledOceanIce.idealized("idealized-5deg")
s0, _ = m.run(m.initial_state(), 1440)              # 30 days of spin-up
s1, rec = m.run(s0, 6, record=True)                  # the window, recorded

# J = the area-mean sea-surface temperature at the end of the window
w = cp.zeros_like(s1["ocean"]["T"])
w[0] = cp.asarray(m.grid["area_t"] * (m.grid["mask_t"] > 0.5))
w /= w.sum()
seed = {"ocean": {"T": w}}                           # dJ / d(end state); what is missing is zero

g = m.adjoint(rec, s0, s1, seed)                     # exact linearization
gh = m.adjoint(rec, s0, s1, seed, mixing="held")     # approximate: the mixing held
dJ_dT0 = g["ocean"]["T"]                             # the shape of s0["ocean"]["T"]

# a tangent: the change of the end state for a small change of the start
d = {"ocean": {"T": 1e-3 * cp.asarray(m.grid["mask_t"])[None] * cp.ones_like(s0["ocean"]["T"])}}
t = m.tangent(rec, s0, s1, d)
lhs = float(cp.sum(w * t["ocean"]["T"]))             # <seed, tangent of the end>
rhs = float(cp.sum(d["ocean"]["T"] * dJ_dT0))        # <direction, gradient>: equal to rounding

# the same gradient keeping 3 states instead of the whole recording
g3, stats = m.adjoint_checkpointed(s0, 6, lambda end: seed, slots=3)
```

- A state, a seed, a direction and a gradient all have one layout:
  `{"ocean": {...}, "ice": {...}, "air": {...}, "q_frazil": array}`; in a seed or a direction
  any entry may be left out.
- `m.run(..., record=True)` keeps every operation of the window and the arrays it used, on
  the card. `m.adjoint` and `m.tangent` walk that recording; both take `mixing=` and
  `frazil=`.
- `scatter="atomic"` (the default) is fast, and two runs differ in their last bits;
  `scatter="deterministic"` repeats to the byte and is slower.
- `held` is another gradient, not a small correction: level by level it can differ from
  `exact` by as much as the gradient itself, because the exact one includes how each level's
  temperature changes the mixing. Summed over a column, as the maps are, they are close where
  both are confirmed.
- The Python calls do **not** run the door's finite-difference check. Call
  `gpuwm_ocean.ad.sensitivity.check_map`, or a comparison with differences of `m.run`, is
  needed before a gradient over more than a few steps is trusted.
- With an outside atmosphere, record through the coupler instead (docs/coupling.md,
  "Derivatives"): the gradient then also comes back for every step's imports.

## Memory, time and checkpoints

The recording grows with the window and with the grid, and it is kept on the card.

When a window's recording does not fit, give `--slots N` (`slots=` in Python): the adjoint
then keeps at most N states and recomputes the rest, with the fewest forward steps possible
for N (`gpuwm.ad.revolve`). The result equals the full recording's byte for byte in
deterministic mode (the checkpoint check of `adjoint-test`).

The adjoint is slow against the forward: over 3 steps on the real 1-degree grid about 13 s
against 0.07 s (the release build, a 16 GB sm_120 card). Nothing in 0.1.0 is tuned for adjoint
speed.

## Before a gradient is used

1. `gpuwm-ocean adjoint-test` on the same grid or case exits 0 (add `--mixing held` to test the
   held linearization's transpose; its finite-difference rows then measure closeness and do
   not fail the test).
2. `check.outcome` of the `sensitivity` run is `confirmed`, and `check.items` has been read.
3. The map has been opened and looked at.
4. The gradient is reported with the linearization (`exact` or `held`), the window, the
   spin-up, the scatter mode, and the card.
