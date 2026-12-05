# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""Kernel compile and launch, and the operation record the derivatives replay.

Every forward kernel in ``gpuwm_ocean/kernels/*.cu`` is compiled once per process by NVRTC
through CuPy (no compiler, no shared library on the user's machine). Forward launches are
always the package's own kernels.

A :class:`Recording` is a list of the operations one or more steps ran: which kernel, with
which arrays, scalars and launch shape, plus the few linear array operations the coupling
does in Python (taking the top level of a 3-D field, a sign flip, a scale, a mean). Arrays
are never written after they are made, so a recording needs no snapshots: it keeps the
arrays alive. The adjoint sweep walks the record backwards and calls the kernels generated
by ``cuda-ad-gen`` through :class:`gpuwm.ad.kernels.DerivativeKernels`; the tangent-linear
sweep walks it forwards. Gradients and tangents are keyed by array identity, so an array
read by several operations collects every contribution.

Nothing here imports ``gpuwm.ad`` until a derivative is asked for: a forward run never loads
it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path

import numpy as np

KERNEL_DIR = Path(__file__).resolve().parent / "kernels"
GENERATED_DIR = KERNEL_DIR / "generated"

#: forward source file and generated stem of each kernel
KERNELS = {
    "ocean_eos_hydrostatic": "ocean_eos_hydrostatic",
    "ocean_kpp_mixing": "ocean_kpp",
    "ocean_baroclinic_mom": "ocean_baroclinic_mom",
    "ocean_bt_step_eta": "ocean_barotropic",
    "ocean_bt_step_uv": "ocean_barotropic",
    "ocean_bt_reconcile": "ocean_barotropic",
    "ocean_tracer_adv_horiz": "ocean_tracer_adv_diff",
    "ocean_tracer_vert_mix": "ocean_tracer_adv_diff",
    "ocean_polar_filter_tracers": "ocean_polar_filter",
    "ocean_polar_filter_vel": "ocean_polar_filter",
    "seaice_evp_stress": "seaice_evp_stress",
    "seaice_evp_momentum": "seaice_evp_momentum",
    "seaice_advect_ridge": "seaice_advect",
    "seaice_thermo_multilayer": "seaice_thermo_multilayer",
    "coupler_bulk_ly04": "coupler_bulk_ly04",
    "coupler_ice_ocean_merge": "coupler_ice_ocean_merge",
    "coupler_remap_csr": "coupler_remap_csr",
    "slab_atm_step": "slab_atm",
}
#: kernels laid out on (row, column) of the ocean grid with j_offset/j_end row arguments
ROW_KERNELS = {k for k in KERNELS if k.startswith(("ocean_", "seaice_"))}
#: one-dimensional kernels over ocean cells whose arrays can all be cut into contiguous pieces
ELEMENTWISE_KERNELS = {"coupler_bulk_ly04", "coupler_ice_ocean_merge"}

BLOCK_2D = (16, 16, 1)
BLOCK_1D = (128, 1, 1)
#: bytes the per-thread derivative tape takes per node (float64 node and its adjoint)
_NODE_BYTES = 24 + 8
#: card memory one adjoint launch may give its tapes
TAPE_BUDGET_BYTES = 1 << 30
SCATTER_MODES = ("atomic", "deterministic")
#: how the tangent-linear and adjoint treat the KPP mixing and the frazil flux: "exact" (the
#: default: the derivative of the forecast's own kernels) or "held" (approximate: that kernel's
#: outputs are held at their values along the recorded run, so no perturbation passes through
#: them; the adjoint stays the exact transpose of the held tangent-linear)
LINEARIZATION_MODES = ("exact", "held")


def check_mode(name: str, value: str) -> str:
    """``value`` if it is one of :data:`LINEARIZATION_MODES`, else a ValueError naming ``name``."""
    if value not in LINEARIZATION_MODES:
        raise ValueError(f"{name} must be one of {LINEARIZATION_MODES}, got {value!r}")
    return value


def _meta_all() -> dict:
    out = {}
    for stem in sorted(set(KERNELS.values())):
        meta = json.loads((GENERATED_DIR / f"{stem}_ad_meta.json").read_text(encoding="utf-8"))
        for k in meta["kernels"]:
            out[k["name"]] = k["args"]
    return out


@dataclass
class Op:
    """One recorded operation.

    kind "kernel": ``name`` is a forward kernel, ``arrays`` every pointer argument by name,
    ``outs`` the names of its outputs, ``scalars`` its scalar arguments.
    kind "lincomb": ``out`` = sum of coefficient times array over ``terms``.
    kind "level": ``out`` = ``src[level]`` (a copy).
    """
    kind: str
    name: str = ""
    arrays: dict = field(default_factory=dict)
    outs: tuple = ()
    scalars: dict = field(default_factory=dict)
    shape: tuple = ()
    terms: tuple = ()
    out: object = None
    src: object = None
    level: int = 0


class Recording:
    """The operations of one or more steps, in the order they ran."""

    def __init__(self):
        self.ops: list[Op] = []

    def __len__(self):
        return len(self.ops)


class Runtime:
    """Compiled forward kernels of one model configuration (float64)."""

    def __init__(self, nz_max: int, *, strict: bool = False, defines=(), regularise=(),
                 smooth_forward: bool = False):
        """``defines``: extra NVRTC ``-D`` options (from :func:`gpuwm_ocean.params.defines`),
        empty for a model at every default. ``regularise``: smoothed-variant families whose
        derivative replaces the forecast kernel's (see :mod:`gpuwm_ocean.params`);
        ``smooth_forward`` runs those copies in the forecast as well."""
        from .params import check_combination, check_regularise, variant_kernels
        import cupy as cp
        self.cp = cp
        if nz_max < 1:
            raise ValueError("nz_max must be at least 1")
        self.nz_max = int(nz_max)
        self.strict = bool(strict)
        if strict:
            # gpuwm's compile hook (armed when gpuwm is imported, as the derivative code does)
            # drops no-contraction requests unless its numerics mode is strict.
            import os
            import sys
            os.environ.setdefault("GPUWM_NUMERICS", "strict")
            num = sys.modules.get("gpuwm.numerics")
            if num is not None and num.mode() != "strict":
                raise ValueError("strict numerics needs GPUWM_NUMERICS=strict before gpuwm is imported")
        opts = ["-std=c++17", "-DREAL_T=double", f"-DOCN_MAX_NZ={self.nz_max}"]
        if strict:
            # Proof mode: no floating-point contraction, IEEE divide and square root.
            opts += ["--fmad=false", "--prec-div=true", "--prec-sqrt=true"]
        opts += [str(d) for d in defines]
        self.options = tuple(opts)
        self.regularise = check_regularise(regularise)
        check_combination(self.regularise, smooth_forward)
        self.smooth_forward = bool(smooth_forward) and bool(self.regularise)
        self.variant = variant_kernels(self.regularise)
        self.meta = _meta_all()
        self._modules: dict[str, object] = {}
        self._functions: dict[str, object] = {}
        self._deriv: dict[str, object] = {}
        self.max_nodes: dict[str, int] = {}
        self.peak_nodes: dict[str, int] = {}
        self.recording: Recording | None = None

    # -- forward ---------------------------------------------------------------
    def function(self, kernel: str):
        fn = self._functions.get(kernel)
        if fn is None:
            stem_file = KERNELS[kernel]
            smooth = self.smooth_forward and kernel in self.variant
            key = ("smooth/" if smooth else "") + stem_file
            mod = self._modules.get(key)
            if mod is None:
                src = (KERNEL_DIR / f"{key}.cu").read_text(encoding="utf-8")
                names = [k for k, s in KERNELS.items() if s == stem_file]
                mod = self.cp.RawModule(code=src, options=self.options, name_expressions=names)
                mod.compile()
                self._modules[key] = mod
            fn = mod.get_function(kernel)
            self._functions[kernel] = fn
        return fn

    def _scalar(self, a, value):
        if a["type"] in ("real", "double", "float"):
            return np.float64(value)
        return np.int32(value)

    def _launch_args(self, kernel: str, arrays: dict, scalars: dict) -> list:
        args = []
        for a in self.meta[kernel]:
            name, role = a["name"], a["role"]
            if role in ("in", "out", "passive_ptr"):
                try:
                    args.append(arrays[name])
                except KeyError:
                    raise KeyError(f"{kernel}: no array given for argument {name!r}") from None
            else:
                try:
                    args.append(self._scalar(a, scalars[name]))
                except KeyError:
                    raise KeyError(f"{kernel}: no value given for scalar {name!r}") from None
        return args

    def launch_shape(self, kernel: str, scalars: dict):
        if kernel in ROW_KERNELS:
            ny, nx = int(scalars["ny"]), int(scalars["nx"])
            rows = int(scalars["j_end"]) - int(scalars["j_offset"])
            return ((nx + 15) // 16, (rows + 15) // 16, 1), BLOCK_2D
        n = int(scalars.get("n", scalars.get("n_rows", scalars.get("n_cells", 0))))
        return ((n + BLOCK_1D[0] - 1) // BLOCK_1D[0], 1, 1), BLOCK_1D

    def call(self, kernel: str, inputs: dict, outs: dict, scalars: dict) -> dict:
        """Run forward ``kernel``; ``outs`` maps each output name to its shape.

        Inputs must be float64 (or int32 index) arrays. Outputs are new zero-filled float64
        arrays. Row kernels are given ``j_offset = 0`` and ``j_end = ny`` here.
        """
        cp = self.cp
        scal = dict(scalars)
        if kernel in ROW_KERNELS:
            scal.setdefault("j_offset", 0)
            scal.setdefault("j_end", int(scal["ny"]))
        out_arrays = {name: cp.zeros(shape, dtype=np.float64) for name, shape in outs.items()}
        arrays = {**inputs, **out_arrays}
        grid, block = self.launch_shape(kernel, scal)
        self.function(kernel)(grid, block, tuple(self._launch_args(kernel, arrays, scal)))
        if self.recording is not None:
            self.recording.ops.append(Op("kernel", name=kernel, arrays=arrays, outs=tuple(outs),
                                         scalars=scal))
        return out_arrays

    def level(self, src, k: int = 0):
        """A copy of ``src[k]`` (the top level of a 3-D field when k = 0)."""
        out = src[k].copy()
        if self.recording is not None:
            self.recording.ops.append(Op("level", src=src, out=out, level=int(k)))
        return out

    def lincomb(self, terms):
        """sum(c * x for c, x in terms), evaluated left to right, as a new array.

        Each product is rounded, then added to the running sum and rounded, in the order of the
        terms: the bits of ``x0 * c0``, then ``out + x * c`` for each further term, as array
        operations give them. Float64 arrays of one shape take one launch that does exactly that
        (each multiply and add rounded on its own, never contracted); others take the array
        operations."""
        terms = tuple((float(c), x) for c, x in terms)
        c0, x0 = terms[0]
        if _one_pass(terms):
            out = self._lincomb_one_pass(terms)
        else:
            out = x0 * np.float64(c0)
            for c, x in terms[1:]:
                out = out + x * np.float64(c)
        if self.recording is not None:
            self.recording.ops.append(Op("lincomb", terms=terms, out=out))
        return out

    def _lincomb_one_pass(self, terms):
        cp = self.cp
        x0 = terms[0][1]
        out = cp.empty(x0.shape, dtype=np.float64)
        n = int(x0.size)
        grid = ((n + LINCOMB_BLOCK - 1) // LINCOMB_BLOCK, 1, 1)
        for start in range(0, len(terms), LINCOMB_MAX_TERMS):
            part = terms[start:start + LINCOMB_MAX_TERMS]
            fn = self._lincomb_function(len(part), start > 0)
            args = ([out] if start > 0 else []) + [x for _, x in part] + [np.float64(c) for c, _ in part]
            fn(grid, (LINCOMB_BLOCK, 1, 1), (*args, out, np.int64(n)))
        return out

    def _lincomb_function(self, n_terms: int, carry: bool):
        cache = self.__dict__.setdefault("_lincomb_fns", {})
        key = (n_terms, carry)
        fn = cache.get(key)
        if fn is None:
            name = f"ocn_lincomb_{'carry_' if carry else ''}{n_terms}"
            mod = self.cp.RawModule(code=lincomb_source(n_terms, carry, name), options=("-std=c++17",))
            fn = mod.get_function(name)
            cache[key] = fn
        return fn

    # -- derivatives -------------------------------------------------------------
    def derivative(self, kernel: str):
        stem = KERNELS[kernel] + ("_smooth" if kernel in self.variant else "")
        dk = self._deriv.get(stem)
        if dk is None:
            from gpuwm.ad.kernels import DerivativeKernels
            dk = DerivativeKernels(stem, options=self.options, precision="float64",
                                   generated_dir=GENERATED_DIR, route="rawmodule")
            self._deriv[stem] = dk
        return dk

    def _adjoint_kernel(self, op: Op, seeds: dict, scatter: str) -> dict:
        """Gradients of ``op``'s array inputs (by name) for output adjoints ``seeds`` (by name)."""
        from gpuwm.ad.tape import TapeOverflow
        cp = self.cp
        dk = self.derivative(op.name)
        kernel = op.name
        values = {n: a for n, a in op.arrays.items() if n not in op.outs}
        for n in op.outs:
            values[n] = op.arrays[n]
        grads: dict = {}

        def add(g):
            for n, a in g.items():
                if n in grads:
                    grads[n] += a
                else:
                    grads[n] = a

        while True:
            max_nodes = self.max_nodes.get(kernel, 2048)
            try:
                if kernel in ROW_KERNELS:
                    ny, nx = int(op.scalars["ny"]), int(op.scalars["nx"])
                    per_row = ((nx + 15) // 16) * 16 * max_nodes * _NODE_BYTES
                    rows = max(16, (TAPE_BUDGET_BYTES // max(per_row, 1)) // 16 * 16)
                    for j0 in range(0, ny, rows):
                        j1 = min(ny, j0 + rows)
                        sc = {**op.scalars, "j_offset": j0, "j_end": j1}
                        grid, block = self.launch_shape(kernel, sc)
                        _, g, info = dk.adjoint(kernel, grid, block, values, seeds, sc,
                                                scatter=scatter, max_nodes=max_nodes)
                        self.peak_nodes[kernel] = max(self.peak_nodes.get(kernel, 0), info["peak_nodes"])
                        add(g)
                elif kernel in ELEMENTWISE_KERNELS or kernel == "coupler_remap_csr":
                    n = int(op.scalars.get("n", op.scalars.get("n_rows")))
                    chunk = max(BLOCK_1D[0], (TAPE_BUDGET_BYTES // (max_nodes * _NODE_BYTES))
                                // BLOCK_1D[0] * BLOCK_1D[0])
                    if n <= chunk:
                        grid, block = self.launch_shape(kernel, op.scalars)
                        _, g, info = dk.adjoint(kernel, grid, block, values, seeds, op.scalars,
                                                scatter=scatter, max_nodes=max_nodes)
                        self.peak_nodes[kernel] = max(self.peak_nodes.get(kernel, 0), info["peak_nodes"])
                        add(g)
                    else:
                        for s in range(0, n, chunk):
                            e = min(n, s + chunk)
                            v, sd, sc = self._piece(op, values, seeds, s, e)
                            grid, block = self.launch_shape(kernel, sc)
                            _, g, info = dk.adjoint(kernel, grid, block, v, sd, sc,
                                                    scatter=scatter, max_nodes=max_nodes)
                            self.peak_nodes[kernel] = max(self.peak_nodes.get(kernel, 0), info["peak_nodes"])
                            self._unpiece(op, grads, g, s, e)
                else:
                    grid, block = self.launch_shape(kernel, op.scalars)
                    _, g, info = dk.adjoint(kernel, grid, block, values, seeds, op.scalars,
                                            scatter=scatter, max_nodes=max_nodes)
                    self.peak_nodes[kernel] = max(self.peak_nodes.get(kernel, 0), info["peak_nodes"])
                    add(g)
                return grads
            except TapeOverflow:
                grads.clear()
                self.max_nodes[kernel] = max_nodes * 2
                if self.max_nodes[kernel] > (1 << 22):
                    raise

    def _piece(self, op, values, seeds, s, e):
        """The arguments of a 1-D kernel cut to elements [s, e)."""
        sc = dict(op.scalars)
        if op.name == "coupler_remap_csr":
            v = dict(values)
            v["row_ptr"] = values["row_ptr"][s:e + 1]
            v["y_out"] = values["y_out"].reshape(-1)[s:e]
            sd = {k: a.reshape(-1)[s:e] for k, a in seeds.items()}
            sc["n_rows"] = e - s
            return v, sd, sc
        v = {k: a.reshape(-1)[s:e] for k, a in values.items()}
        sd = {k: a.reshape(-1)[s:e] for k, a in seeds.items()}
        sc["n"] = e - s
        return v, sd, sc

    def _unpiece(self, op, grads, g, s, e):
        for n, a in g.items():
            full = grads.get(n)
            if op.name == "coupler_remap_csr":
                if full is None:
                    grads[n] = a
                else:
                    full += a
                continue
            if full is None:
                full = self.cp.zeros(op.arrays[n].shape, dtype=np.float64)
                grads[n] = full
            full.reshape(-1)[s:e] += a.reshape(-1)

    def adjoint(self, recording: Recording, seeds: list, *, scatter: str = "atomic",
                mixing: str = "exact", frazil: str = "exact") -> dict:
        """Run the adjoint of ``recording``.

        seeds    list of (array, gradient) pairs: d(response)/d(array) for arrays the
                 recording made (or read)
        mixing   "exact" (default) or "held": the outputs of ``ocean_kpp_mixing`` (Kv, Kt,
                 hbl, ghat_T, ghat_S) take no adjoint (approximate; see LINEARIZATION_MODES)
        frazil   "exact" (default) or "held": the ``q_frazil`` output of
                 ``ocean_tracer_vert_mix`` takes no adjoint (approximate)
        returns  dict id(array) -> gradient for every array the recording read
        """
        if scatter not in SCATTER_MODES:
            raise ValueError(f"scatter must be one of {SCATTER_MODES}")
        hold_mixing = check_mode("mixing", mixing) == "held"
        hold_frazil = check_mode("frazil", frazil) == "held"
        cp = self.cp
        grad: dict[int, object] = {}

        def acc(arr, g):
            k = id(arr)
            if k in grad:
                grad[k] += g
            else:
                grad[k] = g.astype(np.float64, copy=True)

        for arr, g in seeds:
            g = cp.asarray(g, dtype=np.float64).reshape(arr.shape)
            if bool(cp.any(g)):
                acc(arr, g)
        for op in reversed(recording.ops):
            if op.kind == "kernel":
                s = {n: grad.pop(id(op.arrays[n])) for n in op.outs if id(op.arrays[n]) in grad}
                if hold_mixing and op.name == "ocean_kpp_mixing":
                    continue
                if hold_frazil and op.name == "ocean_tracer_vert_mix":
                    s.pop("q_frazil", None)
                # A zero seed contributes exactly nothing: skip it, so a run reversed in one
                # piece and the same run reversed step by step add the same terms.
                s = {n: g for n, g in s.items() if bool(cp.any(g))}
                if not s:
                    continue
                g = self._adjoint_kernel(op, s, scatter)
                for n, a in g.items():
                    acc(op.arrays[n], a)
            elif op.kind == "level":
                go = grad.pop(id(op.out), None)
                if go is None or not bool(cp.any(go)):
                    continue
                full = cp.zeros(op.src.shape, dtype=np.float64)
                full[op.level] = go
                acc(op.src, full)
            elif op.kind == "lincomb":
                go = grad.pop(id(op.out), None)
                if go is None or not bool(cp.any(go)):
                    continue
                for c, x in op.terms:
                    acc(x, go * np.float64(c))
        return grad

    def tangent(self, recording: Recording, tangents: list, *, mixing: str = "exact",
                frazil: str = "exact") -> dict:
        """Run the tangent-linear model along ``recording``.

        tangents  list of (array, direction) pairs for arrays the recording read
        mixing    "exact" (default) or "held": ``ocean_kpp_mixing`` passes no tangent
        frazil    "exact" (default) or "held": ``q_frazil`` from ``ocean_tracer_vert_mix``
                  passes no tangent
        returns   dict id(array) -> tangent for every array the recording made or was given
        """
        hold_mixing = check_mode("mixing", mixing) == "held"
        hold_frazil = check_mode("frazil", frazil) == "held"
        cp = self.cp
        tan: dict[int, object] = {}
        for arr, d in tangents:
            tan[id(arr)] = cp.asarray(d, dtype=np.float64).reshape(arr.shape)
        for op in recording.ops:
            if op.kind == "kernel":
                if hold_mixing and op.name == "ocean_kpp_mixing":
                    continue
                ins = {n: tan[id(a)] for n, a in op.arrays.items() if n not in op.outs and id(a) in tan}
                if not ins:
                    continue
                dk = self.derivative(op.name)
                grid, block = self.launch_shape(op.name, op.scalars)
                values = {n: a for n, a in op.arrays.items()}
                _, douts = dk.tangent(op.name, grid, block, values, ins, op.scalars)
                for n in op.outs:
                    if hold_frazil and n == "q_frazil" and op.name == "ocean_tracer_vert_mix":
                        continue
                    tan[id(op.arrays[n])] = douts[n]
            elif op.kind == "level":
                t = tan.get(id(op.src))
                if t is not None:
                    tan[id(op.out)] = t[op.level].copy()
            elif op.kind == "lincomb":
                parts = [(c, tan[id(x)]) for c, x in op.terms if id(x) in tan]
                if parts:
                    out = parts[0][1] * np.float64(parts[0][0])
                    for c, t in parts[1:]:
                        out = out + t * np.float64(c)
                    tan[id(op.out)] = out
        return tan


#: terms one launch of the one-pass lincomb takes (more continue from its running sum)
LINCOMB_MAX_TERMS = 64
LINCOMB_BLOCK = 256


def _one_pass(terms) -> bool:
    """Whether every term is a C-contiguous float64 card array of the first term's shape."""
    x0 = terms[0][1]
    shape = getattr(x0, "shape", None)
    for _, x in terms:
        if (getattr(x, "dtype", None) != np.float64 or getattr(x, "shape", None) != shape
                or not getattr(getattr(x, "flags", None), "c_contiguous", False) or not hasattr(x, "data")
                or type(x).__module__.split(".")[0] != "cupy"):
            return False
    return True


def lincomb_source(n_terms: int, carry: bool, name: str) -> str:
    """CUDA source of the one-pass lincomb over ``n_terms`` terms: the running sum starts at
    ``x0 * c0`` (or, with ``carry``, at ``acc`` from an earlier launch, then adds ``x0 * c0``);
    every product and sum is rounded on its own (__dmul_rn, __dadd_rn: never contracted)."""
    # with ``carry`` the running sum is read from and written to the same array (``acc`` is
    # ``out``), so neither is marked __restrict__
    params = (["const double* acc"] if carry else [])
    params += [f"const double* __restrict__ x{i}" for i in range(n_terms)]
    params += [f"double c{i}" for i in range(n_terms)]
    params += ["double* out" if carry else "double* __restrict__ out", "long long n"]
    first = 0 if carry else 1
    body = ["    double s = acc[i];" if carry else "    double s = __dmul_rn(x0[i], c0);"]
    body += [f"    s = __dadd_rn(s, __dmul_rn(x{t}[i], c{t}));" for t in range(first, n_terms)]
    return (f'extern "C" __global__ void {name}({", ".join(params)}) {{\n'
            "    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\n"
            "    if (i >= n) return;\n" + "\n".join(body) + "\n    out[i] = s;\n}\n")


def tape_budget_rows(nx: int, max_nodes: int) -> int:
    """Rows of a row kernel one adjoint launch covers within TAPE_BUDGET_BYTES."""
    per_row = ((nx + 15) // 16) * 16 * max_nodes * _NODE_BYTES
    return max(16, int(math.floor(TAPE_BUDGET_BYTES / max(per_row, 1))) // 16 * 16)
