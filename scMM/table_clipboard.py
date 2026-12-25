"""Clipboard support for the virtual tables."""

import csv
from io import StringIO
from pathlib import Path


def register_table_assets():
    import streamlit.components.v1 as components

    components.declare_component("scmm_grid", path=str(Path(__file__).with_name("components") / "grid"))


def selection_bounds(selection, nrows, ncols):
    """Clamp inclusive grid coordinates to the current dataset."""
    top, bottom = sorted(int(selection[key]) for key in ("top", "bottom"))
    left, right = sorted(int(selection[key]) for key in ("left", "right"))
    return max(0, top), min(nrows - 1, bottom), max(0, left), min(ncols - 1, right)


def clipboard_tsv(rows):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, delimiter="\t", lineterminator="\r\n")
    writer.writerows(rows)
    return buffer.getvalue().removesuffix("\r\n")
