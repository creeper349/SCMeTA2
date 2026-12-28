import json
from pathlib import Path

import pytest

from scripts.build_optimization_ions import cells


ROOT = Path(__file__).resolve().parents[1]
IONS = json.loads((ROOT / "scMM/config/optimization_ions.json").read_text(encoding="utf-8"))


def test_offline_optimization_panels():
    assert len({r["name"] for r in IONS}) == len(IONS)
    for r in IONS:
        assert r["role"] in {"background", "cell"} and r["polarity"] in {"+", "-"}
        assert r["name"].endswith(r["polarity"])
        assert r["source"].startswith("https://")
    for polarity in "+-":
        panel = [r for r in IONS if r["polarity"] == polarity]
        masses = sorted(r["mz"] for r in panel)
        assert all(b - a > a * 1e-5 for a, b in zip(masses, masses[1:]))
        for role in ("background", "cell"):
            selected = [r for r in panel if r["role"] == role and 450 <= r["mz"] <= 1100]
            assert len(selected) >= 10 and len({r["group"] for r in selected}) >= 2


def test_cell_presets_reproduce_packaged_masses():
    assert {r["name"]: r for r in cells()} == {r["name"]: r for r in IONS if r["role"] == "cell"}


@pytest.mark.parametrize("name, expected", [
    ("Siloxane D6 [M+H]+", 445.12003), ("nylon C24H44N4O4 [M+H]+", 453.34353),
    ("SDS [2M-Na]-", 553.2850), ("Sodium formate [3M-Na]-", 180.97305),
    ("PC 34:1 [M+H]+", 760.5851), ("PC 34:2 [M+H]+", 758.5694),
    ("SM 34:1;O2 [M+H]+", 703.5749), ("PE 34:1 [M-H]-", 716.5236),
    ("TG 50:2 [M+NH4]+", 848.7702), ("TG 52:2 [M+NH4]+", 876.8015),
    ("Chlorophyll a [M+H]+", 893.5426), ("MGDG 34:6 [M+Na]+", 769.4861),
])
def test_control_ion_mass(name, expected):
    mz = next(r["mz"] for r in IONS if r["name"] == name)
    assert mz == pytest.approx(expected, abs=0.00006)
