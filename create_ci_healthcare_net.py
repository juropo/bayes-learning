"""Build the healthcare cross-impact Bayesian network from the .ods sheet.

Node naming follows pyagrum's 2TBN convention:
  * suffix "0" -- present time slice
  * suffix "t" -- next time slice
  * no suffix   -- timeless (static) node
TYYt and KUOt exist only in the t slice. KUOt is the per-timestep death
probability (the population is assumed to stay stable, so death is not
absorbing).

Edges, marginals and cross-impacts are all read from the sheet: a non-empty
block at (row factor i, column factor j) means an edge i -> j. The sheet holds
cross-impact classifications V, converted to multipliers C = sqrt(2)**V.
CPTs are fitted with the KL loss, which penalises relative rather than
absolute deviation -- important since many of the probabilities are small.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyagrum as gum

from cross_impact import diagnostics
from cross_impact.io import multiplier_from_ordinal_scale
from cross_impact.model import CrossImpactNetwork, UncertaintyFactor, build_network
from cross_impact.pyagrum_export import to_pyagrum

SHEET_PATH = Path("~/data/cross-impact-healthcare/cross-impact-healthcare-sheet.ods").expanduser()
SHEET_NAME = "ci_matrix"
OUT_DIR = Path(__file__).parent / "ci-data"

MARGINAL_ROW = 10  # marginals of the column factors
FIRST_DATA_ROW = 11  # first row of the row factors
FIRST_DATA_COL = 3  # first column of the column factors
NAME_ROW = 1  # full names of the column factors
NAME_COL, LABEL_COL, ROW_MARGINAL_COL = 0, 1, 2

# (short name, full name in sheet, number of states), in sheet order
FACTORS = [
    ("GER", "Geriatrinen päivystysosasto", 2),
    ("OMA", "Omalääkäri", 2),
    ("PIS0", "Pitkäaikainen sairaus", 4),
    ("PIH0", "Pitkäaikainen hoito", 4),
    ("LYS0", "Lyhytaikainen sairaus", 4),
    ("LYH0", "Lyhytaikainen hoito", 8),
    ("TOI0", "Toimintakyky", 4),
    ("PISt", "Pitkäaikainen sairaus", 4),
    ("PIHt", "Pitkäaikainen hoito", 4),
    ("LYSt", "Lyhytaikainen sairaus", 4),
    ("LYHt", "Lyhytaikainen hoito", 8),
    ("TOIt", "Toimintakyky", 4),
    ("TYYt", "Tyytyväisyys elämänlaatuun", 3),
    ("KUOt", "Kuollut", 2),
]


def is_name(value) -> bool:
    """A factor name cell: a non-empty string that is not just an index number."""
    return isinstance(value, str) and value.strip() != "" and not re.fullmatch(r"\d+", value.strip())


def bif_label(label: str) -> str:
    """BIF only accepts ASCII labels without spaces: Kyllä -> Kylla, 'Ei mitään' -> Ei_mitaan."""
    label = label.strip().translate(str.maketrans({"ä": "a", "ö": "o", "å": "a", "Ä": "A", "Ö": "O", "Å": "A"}))
    return re.sub(r"[^A-Za-z0-9_]", "_", label)


def column_spans(df: pd.DataFrame) -> list[tuple[str, int, int]]:
    """(full name, start, stop) of each column factor."""
    spans = []
    for c in range(FIRST_DATA_COL, df.shape[1]):
        if pd.isna(df.iat[MARGINAL_ROW, c]):
            continue
        if is_name(df.iat[NAME_ROW, c]) or not spans or spans[-1][2] != c:
            spans.append([str(df.iat[NAME_ROW, c]).strip(), c, c + 1])
        else:
            spans[-1][2] = c + 1
    return [tuple(s) for s in spans]


def row_spans(df: pd.DataFrame) -> list[tuple[str, int, int]]:
    """(full name, start, stop) of each row factor."""
    spans = []
    for r in range(FIRST_DATA_ROW, df.shape[0]):
        if pd.isna(df.iat[r, LABEL_COL]):
            continue
        if is_name(df.iat[r, NAME_COL]) or not spans or spans[-1][2] != r:
            spans.append([str(df.iat[r, NAME_COL]).strip(), r, r + 1])
        else:
            spans[-1][2] = r + 1
    return [tuple(s) for s in spans]


def check_spans(spans, kind: str) -> None:
    if len(spans) != len(FACTORS):
        raise ValueError(f"found {len(spans)} {kind} factors, expected {len(FACTORS)}")
    for (short, full, n), (name, start, stop) in zip(FACTORS, spans):
        if name != full or stop - start != n:
            raise ValueError(f"{kind} factor {short}: found {name!r} with {stop - start} states, expected {full!r} with {n}")


def read_sheet(path: Path = SHEET_PATH) -> tuple[CrossImpactNetwork, dict[int, list[str]]]:
    """Return the elicited network (multipliers as given, uncapped) and the
    state labels, parsed from the sheet."""
    df = pd.read_excel(path, engine="odf", sheet_name=SHEET_NAME, header=None)
    rows, cols = row_spans(df), column_spans(df)
    check_spans(rows, "row")
    check_spans(cols, "column")

    state_labels = {i: [bif_label(str(v)) for v in df.iloc[rs:re_, LABEL_COL]] for i, (_, rs, re_) in enumerate(rows)}

    marginals = []
    for i, ((short, _, _), (_, cs, ce), (_, rs, re_)) in enumerate(zip(FACTORS, cols, rows)):
        m = df.iloc[MARGINAL_ROW, cs:ce].to_numpy(dtype=float)
        if not np.allclose(m, df.iloc[rs:re_, ROW_MARGINAL_COL].to_numpy(dtype=float)):
            raise ValueError(f"{short}: row and column marginals differ")
        total = m.sum()
        if abs(total - 1) > 0.01:
            raise ValueError(f"{short}: marginals sum to {total:.4f}")
        if not np.isclose(total, 1):
            print(f"warning: {short} marginals sum to {total:.4f}, normalising")
            m = m / total
        marginals.append(m)

    parents = {j: [] for j in range(len(FACTORS))}
    cross_impacts = {}
    for i, (_, rs, re_) in enumerate(rows):
        for j, (_, cs, ce) in enumerate(cols):
            block = df.iloc[rs:re_, cs:ce].to_numpy(dtype=float)
            missing = np.isnan(block)
            if missing.all():
                continue
            pi, cj = FACTORS[i][0], FACTORS[j][0]
            if missing.any():
                raise ValueError(f"block {pi} -> {cj} is only partly filled")
            if j <= i:
                raise ValueError(f"block {pi} -> {cj} points backwards in factor order")
            cross_impacts[(i, j)] = multiplier_from_ordinal_scale(block)
            parents[j].append(i)

    factors = [UncertaintyFactor(short, n, tuple(sorted(parents[j]))) for j, (short, _, n) in enumerate(FACTORS)]
    return CrossImpactNetwork(factors, marginals, cross_impacts), state_labels


def build(path: Path = SHEET_PATH, cap: bool = False) -> gum.BayesNet:
    """Fit the network and print diagnostics before and after fitting.

    cap: clip each multiplier to 1 / P(child state) before fitting, so that
    no elicited cross-impact implies a conditional probability above 1.
    Uncapped, such infeasible targets keep pulling on the KL fit even at
    P = 1 and distort the rest of the row and the other edges into the same
    child."""
    network, state_labels = read_sheet(path)
    for f in network.factors:
        if f.parents:
            print(f"{f.name:5} <- {', '.join(network.factors[p].name for p in f.parents)}")
    print("\n" + diagnostics.report(network, state_labels=state_labels) + "\n")

    to_fit = network
    if cap:
        to_fit = CrossImpactNetwork(network.factors, network.marginals, diagnostics.cap_multipliers(network))
    built = build_network(to_fit, loss="kl")

    print("\n" + diagnostics.report(network, built.cpts, state_labels=state_labels, prefit=False))
    return to_pyagrum(built, state_labels=state_labels)


def main() -> None:
    cap = "--cap" in sys.argv
    bn = build(cap=cap)
    gum.saveBN(bn, str(OUT_DIR / ("ci-healthcare-v2-capped.bif" if cap else "ci-healthcare-v2.bif")))


if __name__ == "__main__":
    main()
