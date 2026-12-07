"""Runs notebooks/order_flow_polars_plotly.ipynb end to end on synthetic files.

Every reconciliation assert in the notebook runs, so this fails if the Polars
features drift from the pandas pipeline. PNG export is switched off, so the
test does not need Chrome. Set LOBOFI_SKIP_NOTEBOOK=1 to skip it.
"""
import os
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "order_flow_polars_plotly.ipynb"


@pytest.mark.skipif(os.environ.get("LOBOFI_SKIP_NOTEBOOK") == "1", reason="LOBOFI_SKIP_NOTEBOOK=1")
def test_notebook_runs_on_synthetic_data(monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    monkeypatch.setenv("LOBOFI_NB_MODE", "synthetic")
    monkeypatch.setenv("LOBOFI_NB_PNG", "0")          # numbers only: no Chrome needed
    nb = nbformat.read(NB, as_version=4)
    nbclient.NotebookClient(nb, timeout=600, resources={"metadata": {"path": str(NB.parent)}}).execute()
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []))
    assert "rows match" in text
