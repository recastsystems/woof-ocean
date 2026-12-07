# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The release cut's card gate: the derivative checks at the release size, from the built wheel.

    python tools/release_gate.py --out evidence/<version>/ --wheel dist/<the wheel>      (on the release card)

Runs, with the gpuwm-ocean installed from the wheel being cut (never from this checkout):
  0. the wheel installed alone, as CI's wheel jobs install it: a fresh environment with only numpy, pytest
     and the wheel (``--no-deps``: no gpuwm, no extra), this repository's tests copied out beside it, and
     pytest -m "not gpu". Every environment that runs the other stages has gpuwm, so only this stage sees
     a test that needs gpuwm and does not skip without it. It needs no card;
  1. pytest -m gpu on this repository's tests (the small-size checks); with --case, the fast forward path's
     kernel tests (tests/test_fast_kernels.py) once more on that case (GPUWM_OCEAN_TEST_CASE): its narrowed
     straits, shelf columns and sea ice reach branches the 5 degree test grid does not; and the analysed
     air's tests (tests/test_air_gpu.py), whose real-case test needs a case;
  2. gpuwm-ocean adjoint-test --grid idealized-5deg --spinup-steps 1440 --windows 1,6 --release;
  3. gpuwm-ocean adjoint-test --case CASE --spinup-steps 96 --windows 1,6 --release, when
     --case names a real-Earth 1-degree case built with gpuwm-ocean init (the release record
     uses 2026-11-08);
and writes each receipt and a summary. ``--stages`` runs a part (``alone``, ``cards``, ``5deg``, ``real``) and adds it to
the summary already in ``--out``, so each part can take its own card lease (the release cut's steps book the
real 1-degree part at 24,000 MiB with ``CUPY_GPU_MEMORY_LIMIT`` set: CuPy's pool otherwise grows into whatever
the card has free). Each part's card peak, sampled from nvidia-smi every 5 s, goes into the summary. It refuses the cut when G1, G2 (whole model or any
kernel), G4 or the checkpoint check fails in any receipt, when any direction fails G3 over one
step, or when a G3 fail over a longer window is not named in the scoped-out section of
docs/adjoint.md. The G3 outcomes are written into the summary for the release notes' scope
line. Taking the card goes through the node's pool runner, as every other card job does.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

#: the section of docs/adjoint.md that must name every G3 fail over a window longer than one step
SCOPED_OUT_HEADING = "### Scoped out: G3 fails over longer windows"

#: the environment variable that points the kernel tests at a real case, and the tests that read it
TEST_CASE_ENV = "GPUWM_OCEAN_TEST_CASE"
REAL_CASE_TESTS = ("tests/test_fast_kernels.py", "tests/test_air_gpu.py")


def scoped_out_names(root: Path) -> str:
    text = (root / "docs" / "adjoint.md").read_text(encoding="utf-8")
    if SCOPED_OUT_HEADING not in text:
        return ""
    part = text.split(SCOPED_OUT_HEADING, 1)[1]
    return part.split("\n## ", 1)[0].split("\n### ", 1)[0]


def command() -> str:
    """The gpuwm-ocean command of the environment this script runs in: beside its Python first
    (a virtual environment that was not activated), then on PATH."""
    here = Path(sys.executable).parent
    for name in ("gpuwm-ocean", "gpuwm-ocean.exe"):
        if (here / name).exists():
            return str(here / name)
    found = shutil.which("gpuwm-ocean")
    if found is None:
        raise SystemExit("release_gate: no gpuwm-ocean command beside this Python or on PATH; install the wheel")
    return found


def _tree(pid: int) -> set[int]:
    """``pid`` and every process under it (Linux /proc; just ``pid`` elsewhere)."""
    out, todo = {pid}, [pid]
    proc = Path("/proc")
    if not proc.is_dir():
        return out
    kids: dict[int, list[int]] = {}
    for d in proc.iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    while todo:
        for k in kids.get(todo.pop(), []):
            if k not in out:
                out.add(k)
                todo.append(k)
    return out


def run(cmd, peak: dict | None = None, env: dict | None = None):
    """Run ``cmd`` (in ``env`` when given); with ``peak``, sample the card memory its process tree holds
    (nvidia-smi, every 5 s) into ``peak["card_peak_mib"]`` (None when nvidia-smi is not there)."""
    print("+", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env)
    if peak is not None:
        peak["card_peak_mib"] = None
        smi = shutil.which("nvidia-smi")

        def sample():
            while p.poll() is None and smi:
                try:
                    q = subprocess.run([smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=30).stdout
                    mine = _tree(p.pid)
                    used = sum(int(b) for a, b in (ln.split(",") for ln in q.strip().splitlines() if "," in ln)
                               if int(a) in mine)
                    peak["card_peak_mib"] = max(peak["card_peak_mib"] or 0, used)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
                time.sleep(5.0)
        threading.Thread(target=sample, daemon=True).start()
    return p.wait()


def alone(root: Path, wheel: Path) -> dict:
    """Stage 0: the wheel installed alone (no gpuwm), the tests that need no card, as CI's wheel jobs run them."""
    import tempfile
    import venv
    work = Path(tempfile.mkdtemp(prefix="gpuwm-ocean-alone-"))
    try:
        venv.create(work / "v", with_pip=True)
        py = str(work / "v" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
        for cmd in ([py, "-m", "pip", "install", "-q", "numpy>=2", "pytest"],
                    [py, "-m", "pip", "install", "-q", "--no-deps", str(wheel)]):
            if run(cmd) != 0:
                return {"rc": 1, "why": "install failed: " + " ".join(cmd[3:])}
        if subprocess.run([py, "-c", "import gpuwm"], capture_output=True).returncode == 0:
            return {"rc": 1, "why": "gpuwm is importable in the fresh environment: the stage would not test its absence"}
        shutil.copytree(root / "tests", work / "t" / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        cmd = [py, "-m", "pytest", "-m", "not gpu", "-q", "-p", "no:cacheprovider", "tests"]
        print("+", " ".join(cmd), flush=True)
        return {"rc": subprocess.run(cmd, cwd=work / "t").returncode, "wheel": wheel.name}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", help="a real-Earth 1-degree case folder")
    ap.add_argument("--data", help="remap cache folder")
    ap.add_argument("--wheel", help="the wheel being cut (stage alone installs it into a fresh environment)")
    ap.add_argument("--stages", default="alone,cards,5deg,real",
                    help="comma list of alone (needs --wheel; no card), cards (pytest -m gpu; with --case also the "
                         "fast kernels' tests on that case), 5deg, real "
                         "(needs --case); default all four")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    stages = [x.strip() for x in args.stages.split(",") if x.strip()]
    if any(x not in ("alone", "cards", "5deg", "real") for x in stages):
        ap.error("--stages takes alone, cards, 5deg and real")
    if "alone" in stages and not (args.wheel and Path(args.wheel).is_file()):
        ap.error("--stages alone needs --wheel, the wheel being cut")
    old = json.loads((out / "release-gate.json").read_text()) if (out / "release-gate.json").exists() else {}
    summary = {k: v for k, v in old.items() if k not in ("failures", "stages_run")}
    failures = [f for f in old.get("failures", []) if not any(f.startswith(n) for n in (
        ["installed alone"] * ("alone" in stages) + ["pytest -m gpu"] * ("cards" in stages)
        + ["idealized-5deg"] * ("5deg" in stages) + ["real-1deg"] * ("real" in stages)))]
    if "alone" in stages:
        summary["alone"] = alone(root, Path(args.wheel).resolve())
        if summary["alone"]["rc"] != 0:
            failures.append("installed alone (no gpuwm): pytest -m 'not gpu'")
    if "cards" in stages:
        pk: dict = {}
        rc = run([sys.executable, "-m", "pytest", "-m", "gpu", "-q", str(root / "tests")], pk)
        summary["cards"] = {"rc": rc, **pk}
        if rc != 0:
            failures.append("pytest -m gpu")
        if args.case:
            pk = {}
            case = str(Path(args.case).resolve())
            rc = run([sys.executable, "-m", "pytest", "-m", "gpu", "-q", *(str(root / t) for t in REAL_CASE_TESTS)],
                     pk, env={**os.environ, TEST_CASE_ENV: case})
            summary["cards_real_case"] = {"rc": rc, "case": case, "tests": list(REAL_CASE_TESTS), **pk}
            if rc != 0:
                failures.append(f"pytest -m gpu on the real case: {', '.join(REAL_CASE_TESTS)}")
    jobs = []
    if "5deg" in stages:
        jobs.append(("idealized-5deg", ["--grid", "idealized-5deg", "--spinup-steps", "1440"]))
    if "real" in stages:
        if not args.case:
            ap.error("--stages real needs --case")
        jobs.append(("real-1deg", ["--case", args.case, "--spinup-steps", "96"]))
    for name, extra in jobs:
        receipt = out / f"adjoint-test-{name}.json"
        cmd = [command(), "adjoint-test", *extra, "--windows", "1,6", "--release", "--json", str(receipt)]
        if args.data:
            cmd += ["--data", args.data]
        pk = {}
        run(cmd, pk)
        if not receipt.exists():
            failures.append(f"{name}: no receipt")
            continue
        r = json.loads(receipt.read_text())
        v = r["verdict"]
        summary[name] = {"verdict": v, "G2_per_kernel_worst": r["G2_per_kernel_worst_relative"],
                         "G3": {w: g["summary"] for w, g in r.get("G3", {}).items()}, **pk}
        for gate in ("G1", "G4", "checkpoints"):
            if not v[gate]:
                failures.append(f"{name}: {gate}")
        if not v["G2_whole_model"]:
            failures.append(f"{name}: G2 whole model")
        if v["G2_per_kernel_over_tolerance"]:
            failures.append(f"{name}: G2 per kernel over 1e-12: {v['G2_per_kernel_over_tolerance']}")
        if not v["G3_one_step_no_fail"]:
            failures.append(f"{name}: G3 fails over one step: {v['G3_fails']}")
        named = scoped_out_names(root)
        for w, dirs in v["G3_longer_window_fails"].items():
            missing = [d for d in dirs if f"`{name} {w} {d}`" not in named]
            if missing:
                failures.append(f"{name}: G3 fails over {w} steps not named in docs/adjoint.md: {missing}")
    summary["stages_run"] = stages
    summary["failures"] = failures
    (out / "release-gate.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
