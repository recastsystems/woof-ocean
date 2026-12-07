# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The first fast run on a card compiles the fast path's kernels and captures its CUDA graphs: it says
so in one line, and CuPy's kernel cache keeps the compiled kernels, so the next process compiles
nothing and says nothing. The compile and capture are timed apart from the steps (setup_s, wall_s)."""
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.gpu


def _run(tmp, out, cache):
    env = dict(os.environ, CUPY_CACHE_DIR=str(cache), GPUWM_OCEAN_DATA=str(tmp / "data"))
    env.pop("GPUWM_OCEAN_FAST", None)
    env.pop("CUPY_CACHE_IN_MEMORY", None)
    r = subprocess.run([sys.executable, "-c", "import sys; from gpuwm_ocean.cli import main; sys.exit(main(sys.argv[1:]))",
                        "run", "--grid", "idealized-5deg", "--steps", "2", "--out", out], capture_output=True,
                       text=True, env=env, cwd=tmp)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stderr, json.loads((tmp / out / "run.json").read_text())


def test_the_first_run_says_it_compiled_and_the_second_loads_from_the_cache(tmp_path):
    cache = tmp_path / "kernel-cache"
    err1, rep1 = _run(tmp_path, "first", cache)
    err2, rep2 = _run(tmp_path, "second", cache)
    said = [ln for ln in err1.splitlines() if ln.startswith("fast forward path: first run")]
    assert len(said) == 1 and "compiled" in said[0]
    assert not any(ln.startswith("fast forward path: first run") for ln in err2.splitlines())
    assert rep2["setup_s"] < rep1["setup_s"]
    assert rep1["end_state_sha256"] == rep2["end_state_sha256"]
