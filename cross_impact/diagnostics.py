"""Checks on elicited cross-impact data and on how well a fitted network
reproduces it.

Before fitting (only the CrossImpactNetwork is needed):
- infeasible_cells: multipliers C^ij_kl with C * p_hat^j_k > 1, i.e. the
  elicited value implies P(child = k | parent = l) > 1. No fit can reach
  these; cap_multipliers clips them to the largest feasible value.
- row_sum_inconsistencies: parent states l whose implied conditional
  distribution sum_k C_lk * p_hat_k is far from 1. The fit has to put the
  missing (or remove the excess) probability mass somewhere, and the KL loss
  tends to move it into states with small marginals, where the relative
  change is largest.

After fitting (CPTs from build_network, or read from a pyAgrum BN):
- fit_deviations: for every edge parent -> child, the multiplier the fitted
  network actually implies, P(child = k | parent = l) / P(child = k),
  compared with the elicited one. Deviations are measured on the
  classification scale V (C = base**V, base sqrt(2) by default), so a
  deviation of 1 means "one class off".

report() formats all three as text.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cross_impact.model import CrossImpactNetwork, exact_parent_distribution

DEFAULT_BASE = np.sqrt(2.0)


@dataclass
class Cell:
    parent: int
    child: int
    parent_state: int
    child_state: int
    elicited: float  # multiplier C
    value: float  # meaning depends on the check, see the functions below


@dataclass
class RowSum:
    parent: int
    child: int
    parent_state: int
    implied_sum: float  # sum_k C_lk * p_hat_k


@dataclass
class EdgeFit:
    parent: int
    child: int
    elicited: np.ndarray  # multipliers, shape (n_parent_states, n_child_states)
    fitted: np.ndarray  # multipliers implied by the fitted network, same shape
    deviation: np.ndarray  # |log_base(fitted) - log_base(elicited)|


def cap_multipliers(network: CrossImpactNetwork) -> dict[tuple[int, int], np.ndarray]:
    """Cross-impacts with every multiplier clipped to 1 / p_hat(child state)."""
    return {
        (i, j): np.minimum(C, 1.0 / network.marginals[j][None, :]) for (i, j), C in network.cross_impacts.items()
    }


def infeasible_cells(network: CrossImpactNetwork, tol: float = 1e-9) -> list[Cell]:
    """Cells whose multiplier implies a conditional probability above 1.
    Cell.value is that implied probability C * p_hat_k."""
    cells = []
    for (i, j), C in network.cross_impacts.items():
        implied = C * network.marginals[j][None, :]
        for l, k in zip(*np.nonzero(implied > 1 + tol)):
            cells.append(Cell(i, j, int(l), int(k), float(C[l, k]), float(implied[l, k])))
    return cells


def row_sum_inconsistencies(network: CrossImpactNetwork, max_ratio: float = 1.5) -> list[RowSum]:
    """Parent states whose implied conditional sums to more than max_ratio
    or less than 1 / max_ratio, sorted from worst to mildest."""
    rows = []
    for (i, j), C in network.cross_impacts.items():
        sums = C @ network.marginals[j]
        for l, s in enumerate(sums):
            if s > max_ratio or s < 1 / max_ratio:
                rows.append(RowSum(i, j, l, float(s)))
    return sorted(rows, key=lambda r: -abs(np.log(r.implied_sum)))


def fit_deviations(
    network: CrossImpactNetwork, cpts: list[np.ndarray], base: float = DEFAULT_BASE
) -> list[EdgeFit]:
    """Compare each edge's elicited multipliers with those implied by the
    fitted CPTs (cpts[i] shaped (n_states_i, *sorted parent dims), as
    build_network returns them). Sorted by mean deviation, worst first."""
    fits = []
    for (i, j), C in network.cross_impacts.items():
        pair = exact_parent_distribution(cpts, network.factors, (i, j))  # axes (parent, child), since i < j
        parent_p = pair.sum(axis=1, keepdims=True)
        child_p = pair.sum(axis=0, keepdims=True)
        fitted = pair / np.maximum(parent_p * child_p, 1e-300)
        log_b = np.log(base)
        deviation = np.abs(np.log(np.maximum(fitted, 1e-300)) - np.log(C)) / log_b
        fits.append(EdgeFit(i, j, C, fitted, deviation))
    return sorted(fits, key=lambda f: -f.deviation.mean())


def cpts_from_pyagrum(bn, network: CrossImpactNetwork) -> list[np.ndarray]:
    """Read the CPTs of `network`'s factors from a pyAgrum BN (e.g. one loaded
    from a .bif file), in build_network's layout: (own state, *sorted parents)."""
    cpts = []
    for factor in network.factors:
        order = [factor.name, *(network.factors[p].name for p in sorted(factor.parents))]
        tensor = bn.cpt(factor.name)
        # pyAgrum's toarray() lists the tensor's variables in reverse of tensor.names
        array = tensor.toarray()
        axes_names = list(reversed(tensor.names))
        cpts.append(np.transpose(array, [axes_names.index(n) for n in order]))
    return cpts


def report(
    network: CrossImpactNetwork,
    cpts: list[np.ndarray] | None = None,
    state_labels: dict[int, list[str]] | None = None,
    base: float = DEFAULT_BASE,
    max_ratio: float = 1.5,
    top: int = 10,
    prefit: bool = True,
) -> str:
    """Text report of the checks above. `network` should hold the elicited
    (uncapped) multipliers; pass `cpts` to include the post-fit section, and
    prefit=False to leave out the checks on the elicited data alone."""
    names = [f.name for f in network.factors]

    def state(i: int, s: int) -> str:
        labels = (state_labels or {}).get(i)
        return f"{names[i]}={labels[s] if labels else s}"

    def V(c: float) -> str:
        return f"{np.log(c) / np.log(base):.1f}"

    lines = []
    if prefit:
        cells = infeasible_cells(network)
        lines.append(f"Infeasible cross-impacts (imply P > 1): {len(cells)}")
        for c in sorted(cells, key=lambda c: -c.value)[:top]:
            max_v = np.log(1 / network.marginals[c.child][c.child_state]) / np.log(base)
            lines.append(
                f"  {state(c.parent, c.parent_state)} -> {state(c.child, c.child_state)}: "
                f"V={V(c.elicited)} implies P={c.value:.2f} (max feasible V={max_v:.1f})"
            )
        if len(cells) > top:
            lines.append(f"  ... and {len(cells) - top} more")

        lines.append("")
        rows = row_sum_inconsistencies(network, max_ratio)
        lines.append(f"Rows whose implied conditional sums outside [{1 / max_ratio:.2f}, {max_ratio:.2f}]: {len(rows)}")
        for r in rows[:top]:
            lines.append(f"  {state(r.parent, r.parent_state)} -> {names[r.child]}: sums to {r.implied_sum:.2f}")
        if len(rows) > top:
            lines.append(f"  ... and {len(rows) - top} more")

    if cpts is not None:
        feasible = CrossImpactNetwork(network.factors, network.marginals, cap_multipliers(network))
        fits = fit_deviations(feasible, cpts, base)
        all_dev = np.concatenate([f.deviation.ravel() for f in fits])
        if lines:
            lines.append("")
        lines.append(
            "Fit: |fitted V - elicited V| over all cells (elicited V capped to feasible): "
            f"mean {all_dev.mean():.2f}, median {np.median(all_dev):.2f}, "
            f"90th pct {np.percentile(all_dev, 90):.2f}, max {all_dev.max():.1f}, "
            f"{(all_dev > 2).sum()}/{all_dev.size} cells off by more than 2"
        )
        lines.append(f"Worst edges (mean deviation; worst cell: elicited V / fitted V):")
        for f in fits[:top]:
            l, k = np.unravel_index(f.deviation.argmax(), f.deviation.shape)
            lines.append(
                f"  {names[f.parent] + ' -> ' + names[f.child]:14} {f.deviation.mean():5.2f}   "
                f"{state(f.parent, l)} -> {state(f.child, k)}: {V(f.elicited[l, k])} / {V(f.fitted[l, k])}"
            )
    return "\n".join(lines)
