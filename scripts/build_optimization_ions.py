"""Rebuild the offline ion presets. Run from the project root using python -m scripts.build_optimization_ions."""
import argparse
import csv
import json
from pathlib import Path
import re
from urllib.request import urlopen

from scMM.util.annotation import DEFAULT_ADDUCTS_NEG, DEFAULT_ADDUCTS_POS, ELECTRON

REV = "e502bbd8f0fb6c57a6c6e17c8274aa7cb1ad6713"
BASE = f"stanstrup/commonMZ/{REV}/inst/extdata"
OUT = Path(__file__).resolve().parents[1] / "scMM/config/optimization_ions.json"
MASS = dict(C=12., H=1.00782503223, N=14.00307400443, O=15.99491461957, F=18.99840316273,
            Na=22.989769282, Mg=23.985041697, Si=27.97692653465, P=30.97376199842,
            S=31.9720711744, Cl=34.968852682)
SHIFTS = {a: d["mass_shift"] for a, d in {**DEFAULT_ADDUCTS_POS, **DEFAULT_ADDUCTS_NEG}.items()}
SHIFTS["[M+H-CH4]+"] = SHIFTS["[M+H]+"] - MASS["C"] - 4 * MASS["H"]
SHIFTS["[M-Cl]+"] = -MASS["Cl"] - ELECTRON


def mass(formula):
    return sum(MASS[symbol] * int(count or 1) for symbol, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula))


def ion(group, name, mz, polarity, source, role="background"):
    return dict(role=role, group=group, name=name, mz=round(mz, 6), polarity=polarity, source=source)


def common_table(filename, cache):
    path = cache / filename if cache else None
    if path and path.exists():
        return path.read_text(encoding="utf-8-sig")
    with urlopen(f"https://raw.githubusercontent.com/{BASE}/{filename}", timeout=40) as response:
        content = response.read().decode("utf-8-sig")
    if path:
        cache.mkdir(exist_ok=True, parents=True)
        path.write_text(content, encoding="utf-8")
    return content


def background(cache=None):
    families = {
        "Plasticizers": {"Dibutylphthalate", "Diisooctyl phthalate", "DEHA", "DBS", "TPP", "TBP",
                         "Dimethyl phthalate", "n-BBS", "n-butyl benzenesulfonamide"},
        "Additives": {"BHA", "Irganox", "DDTDP", "nylon"},
        "Surfactants": {"DPDMA", "SPDMA", "DSDMA", "BTAC-228", "Palmitamidopropyl-trimonium chloride", "CHAPS"},
        "Solvents": {"Methanol", "ACN", "DMSO", "Dimethyl formamide", "TEA", "Sodium acetate",
                     "Formic acid", "Acetic Acid", "Methanesulfuric acid", "Trifluoroacetic acid, TFA"},
    }
    groups = {name: group for group, names in families.items() for name in names}
    for sign in "+-":
        filename = f"contaminants_{sign}.tsv"
        rows = csv.DictReader(common_table(filename, cache).splitlines(), delimiter="\t")
        for r in rows:
            name, formula, adduct = (r[field].strip() for field in ("compound_ID", "molecular_formula", "ion_type"))
            if sign == "+" and r["ESI "].strip() != "X":
                continue
            group = groups.get(name, name)
            if name in {"PEG", "PPG"}:
                count = re.search(r"A(\d+)B", adduct)
                if not count or (n := int(count[1])) < 5:
                    continue
                neutral = n * mass(formula[1:formula.index("]")]) + mass("H2O")
                name, adduct = f"{name} {n}", re.sub(r"A\d+B", "M", adduct)
            elif name == "Polysiloxane":
                n = int(formula.split("]")[1])
                name, neutral = f"Siloxane D{n}", n * mass("C2H6SiO")
            elif name in {"Triton", "Tween"}:
                n = int(re.search(r"\d+", adduct)[0])
                core = formula[1:formula.index("]")]
                if n < 5 or (name == "Triton" and core != "C14H22O") or float(r["mz"]) > 1100:
                    continue
                neutral = mass(core) + n * mass("C2H4O")
                name, adduct = f"{name} {core} EO{n}", re.sub(r"AB\d+", "M", adduct)
            elif name in groups and adduct in SHIFTS:
                neutral = mass(formula)
                if name in {"DDTDP", "nylon"}:
                    name = f"{name} {formula}"
            else:
                continue
            mz = neutral + SHIFTS[adduct]
            if abs(mz - float(r["mz"])) > .00003:
                raise ValueError(f"{filename}:{rows.line_num} Check formula or adduct for {name} ({mz} vs {r['mz']})")
            url = f"https://github.com/stanstrup/commonMZ/blob/{REV}/inst/extdata/{filename}#L{rows.line_num}"
            yield ion(group, f"{name} {adduct}", mz, sign, url)

    # The repeat masses come from commonMZ. Cluster stoichiometry defines the theoretical series.
    filename = "repeating_units_-.tsv"
    repeats = list(csv.DictReader(common_table(filename, cache).splitlines(), delimiter="\t"))
    # [2M-Na]- of sodium formate lies within 1 ppm of [TFA-H]-.
    for label, unit, minimum, maximum in [("Sodium formate", "CHNaO2", 3, 16),
                                          ("Sodium acetate", "C2H3NaO2", 2, 13),
                                          ("SDS", "C12H25SO4Na", 1, 4)]:
        formula_mass = mass(unit)
        line = next(i for i, row in enumerate(repeats, 2) if abs(float(row["mz_diff"]) - formula_mass) < .00002)
        url = f"https://github.com/stanstrup/commonMZ/blob/{REV}/inst/extdata/{filename}#L{line}"
        for n in range(minimum, maximum + 1):
            mz = n * formula_mass - SHIFTS["[M+Na]+"]
            yield ion("Salt clusters" if label != "SDS" else "Surfactants",
                      f"{label} [{n if n > 1 else ''}M-Na]-", mz, "-", url)


def cells():
    plasma = "https://doi.org/10.3389/fimmu.2022.822272"
    algae = "https://pstorage-acs-6854636.s3.amazonaws.com/5325988/jf6b00541_si_001.pdf#page=8"
    pe = "https://www.rsc.org/suppdata/mb/b9/b927494d/b927494d.pdf#page=5"
    pigment = "https://doi.org/10.3389/fbioe.2022.885977"
    # Add the measured total acyl (or sphingoid + acyl) composition CnH(2n-2db) to the class offset.
    panels = [
        ("PC", "C8H16NO8P", "[M+H]+", plasma, "32:0 32:1 34:0 34:1 34:2 34:3 36:1 36:2 36:3 36:4 38:4 38:5 38:6 40:6"),
        ("SM", "C5H13N2O6P", "[M+H]+", plasma, "32:1 34:1 34:2 36:1 36:2 38:1"),
        ("TG", "C3H2O6", "[M+NH4]+", plasma, "48:1 48:2 50:1 50:2 50:3 50:4 52:1 52:2 52:3 52:4 52:5 54:2 54:3 54:4 54:5 54:6"),
        ("PE", "C5H10NO8P", "[M-H]-", pe, "32:0 34:1 34:3 36:1 36:2 36:3 36:4 38:3"),
        ("PG", "C6H11O10P", "[M-H]-", algae, "34:1 34:2 34:3 34:4"),
        ("PI", "C9H15O13P", "[M-H]-", algae, "34:1 34:2 34:3"),
        ("MGDG", "C9H14O10", "[M+Na]+", algae, "34:5 34:6 36:6"),
        ("DGDG", "C15H24O15", "[M+Na]+", algae, "34:1 34:2 34:5 34:6"),
    ]
    for group, base, adduct, source, series in panels:
        for chains in series.split():
            c, db = map(int, chains.split(":"))
            neutral = mass(base) + c * MASS["C"] + (2*c - 2*db) * MASS["H"]
            oxygenation = ";O2" if group == "SM" else ""
            yield ion(group, f"{group} {chains}{oxygenation} {adduct}", neutral + SHIFTS[adduct], adduct[-1], source, "cell")
    for label, formula in [("a", "C55H72MgN4O5"), ("b", "C55H70MgN4O6")]:
        yield ion("Chlorophyll", f"Chlorophyll {label} [M+H]+", mass(formula) + SHIFTS["[M+H]+"], "+", pigment, "cell")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Cache the three published commonMZ tables in this directory.")
    args = parser.parse_args()
    rows = sorted([*background(args.cache), *cells()], key=lambda r: (r["role"], r["group"], r["mz"]))
    OUT.write_text("[\n" + ",\n".join("  " + json.dumps(row) for row in rows) + "\n]\n", encoding="utf-8")
    print(f"{len(rows)} ions written to {OUT}")
