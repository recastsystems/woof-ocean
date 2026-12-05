# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
"""The committed derivative kernels were generated from the forward kernels as they are now.

A forward kernel changed without regenerating fails here (python tools/regen.py rebuilds them;
the CI regen job checks every byte)."""
import hashlib
import json
import re

from gpuwm_ocean.runtime import GENERATED_DIR, KERNEL_DIR, KERNELS

MANIFEST = json.loads((GENERATED_DIR / "MANIFEST.json").read_text())


def test_every_kernel_has_generated_derivatives():
    plain = [e for e in MANIFEST["entries"] if not e["source"].startswith("smooth/")]
    assert set(KERNELS.values()) == {e["stem"] for e in plain}
    assert {k for e in plain for k in e["kernels"]} == set(KERNELS)


def test_every_smoothed_variant_has_generated_derivatives():
    from gpuwm_ocean.params import REGULARISE
    smooth = {e["source"]: e for e in MANIFEST["entries"] if e["source"].startswith("smooth/")}
    for fam, (kernels, src) in REGULARISE.items():
        e = smooth[f"smooth/{src}"]
        assert set(kernels) <= set(e["kernels"]), fam
        assert e["stem"] == src[:-3] + "_smooth"
        # the variant takes exactly the forecast kernel's arguments
        a = json.loads((GENERATED_DIR / f"{src[:-3]}_ad_meta.json").read_text())
        b = json.loads((GENERATED_DIR / f"{e['stem']}_ad_meta.json").read_text())
        assert [k["args"] for k in a["kernels"]] == [k["args"] for k in b["kernels"]], fam


def test_generated_headers_pin_the_forward_source():
    for e in MANIFEST["entries"]:
        sha = hashlib.sha256((KERNEL_DIR / e["source"]).read_bytes()).hexdigest()
        for suffix in ("_tl.cu", "_ad.cu"):
            text = (GENERATED_DIR / f"{e['stem']}{suffix}").read_text()
            m = re.search(r"Forward source sha256: ([0-9a-f]{64})", text)
            assert m and m.group(1) == sha, f"{e['stem']}{suffix} is stale against {e['source']}"
            assert f"from gpuwm_ocean/kernels/{e['source']}" in text.splitlines()[0]
        meta = json.loads((GENERATED_DIR / f"{e['stem']}_ad_meta.json").read_text())
        assert meta["source_sha256"] == sha
        assert meta["source"] == f"gpuwm_ocean/kernels/{e['source']}"


def test_forward_kernel_files_carry_the_notice():
    for f in (sorted(KERNEL_DIR.glob("*.cu")) + sorted((KERNEL_DIR / "smooth").glob("*.cu"))
              + sorted((KERNEL_DIR / "fast").glob("*.cu"))):
        head = f.read_text().splitlines()[:3]
        assert head[0] == "// SPDX-License-Identifier: Apache-2.0", f
        assert head[1] == "// Copyright 2026 ArWen contributors", f
        assert "not bitwise to MOM6, CICE" in head[2], f
