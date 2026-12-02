# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 ArWen contributors
import pytest


def _has_card() -> bool:
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def pytest_configure(config):
    # also registered in pyproject.toml; this keeps the marker known when tests/ is run alone
    # (copied out of the source distribution, beside an installed wheel)
    config.addinivalue_line("markers", "gpu: needs a CUDA card (skipped without one)")


def pytest_collection_modifyitems(config, items):
    if _has_card():
        return
    skip = pytest.mark.skip(reason="needs a CUDA card")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
