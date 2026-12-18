import numpy as np
import pyagrum as gum
import pytest

from cross_impact import CrossImpactNetwork, UncertaintyFactor, build_network, energy_network, to_pyagrum
from cross_impact.diagnostics import (
    cap_multipliers,
    cpts_from_pyagrum,
    fit_deviations,
    infeasible_cells,
    report,
    row_sum_inconsistencies,
)


def _two_node(C):
    factors = [UncertaintyFactor("A", 2), UncertaintyFactor("B", 3, (0,))]
    marginals = [np.array([0.5, 0.5]), np.array([0.6, 0.3, 0.1])]
    return CrossImpactNetwork(factors, marginals, {(0, 1): np.asarray(C, dtype=float)})


def test_infeasible_cells_and_cap():
    network = _two_node([[1.0, 1.0, 20.0], [1.0, 1.0, 1.0]])  # 20 * 0.1 = 2 > 1
    cells = infeasible_cells(network)
    assert [(c.parent_state, c.child_state) for c in cells] == [(0, 2)]
    assert cells[0].value == pytest.approx(2.0)
    assert cap_multipliers(network)[(0, 1)][0, 2] == pytest.approx(10.0)


def test_row_sum_inconsistencies():
    network = _two_node([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]])  # row 1 sums to 0.5
    rows = row_sum_inconsistencies(network, max_ratio=1.5)
    assert [(r.parent_state, round(r.implied_sum, 6)) for r in rows] == [(1, 0.5)]


def test_cpts_from_pyagrum_roundtrip():
    network = energy_network()
    built = build_network(network)
    cpts = cpts_from_pyagrum(to_pyagrum(built), network)
    for a, b in zip(built.cpts, cpts):
        assert a.shape == b.shape
        assert np.allclose(a, b)


def test_fit_deviations_match_pyagrum_inference():
    network = energy_network()
    built = build_network(network)
    bn = to_pyagrum(built)
    for fit in fit_deviations(network, built.cpts):
        parent, child = network.factors[fit.parent].name, network.factors[fit.child].name
        prior = np.array(gum.getPosterior(bn, target=child, evs={}).tolist())
        for l in range(fit.fitted.shape[0]):
            posterior = np.array(gum.getPosterior(bn, target=child, evs={parent: l}).tolist())
            assert np.allclose(fit.fitted[l], posterior / prior, atol=1e-8)


def test_report_runs():
    network = energy_network()
    text = report(network, build_network(network).cpts)
    assert "Infeasible" in text and "Worst edges" in text
