"""Port of energy_network.m: the small 3-factor Soisalo example worked
through in Section 3 of Roponen & Salo (2024). Expected values are read
directly off Tables 1, 2 and 4 of the paper."""

import numpy as np
import pytest

from cross_impact import build_network, energy_network, scenario_probability
from cross_impact.model import exact_parent_distribution, extend_joint, parent_joint_distribution

# Table 4, "2nd iteration": p(renewables | nuclear), columns = nuclear state.
TABLE_4_RENEWABLES_GIVEN_NUCLEAR = np.array(
    [
        [0.10, 0.50, 0.50],
        [0.17, 0.25, 0.21],
        [0.37, 0.20, 0.28],
        [0.36, 0.06, 0.02],
    ]
)


def test_marginals_are_matched_exactly():
    network = energy_network()
    built = build_network(network, return_joint=True)

    for i, marginal in enumerate(network.marginals):
        other_axes = tuple(a for a in range(built.joint.ndim) if a != i)
        recovered = built.joint.sum(axis=other_axes)
        assert np.allclose(recovered, marginal, atol=1e-6)


def test_joint_distribution_sums_to_one():
    built = build_network(energy_network(), return_joint=True)
    assert built.joint.sum() == pytest.approx(1.0)


def test_renewables_cpt_matches_paper_table_4():
    built = build_network(energy_network(), return_joint=True)
    # cpts[1] has shape (n_renewables, n_nuclear) since node 1's only parent is node 0.
    assert np.allclose(built.cpts[1], TABLE_4_RENEWABLES_GIVEN_NUCLEAR, atol=0.02)


def test_scenario_probability_matches_joint_lookup():
    built = build_network(energy_network(), return_joint=True)
    scenario = (1, 2, 0)
    assert scenario_probability(built, scenario) == pytest.approx(built.joint[scenario], abs=1e-9)


def test_default_parent_distribution_matches_running_joint():
    # Without return_joint, parent distributions come from variable
    # elimination over the fitted CPTs; for the same CPTs that must equal
    # marginalizing the full joint, and the fitted network must still
    # reproduce every marginal.
    network = energy_network()
    built = build_network(network)
    assert built.joint is None

    joint = None
    for factor, cpt in zip(network.factors, built.cpts):
        joint = extend_joint(joint, tuple(sorted(factor.parents)), cpt)
    for subset in [(0,), (1,), (0, 1), (0, 2), (1, 2)]:
        expected = parent_joint_distribution(joint, subset)
        assert np.allclose(exact_parent_distribution(built.cpts, network.factors, subset), expected, atol=1e-12)
    for i, marginal in enumerate(network.marginals):
        other_axes = tuple(a for a in range(joint.ndim) if a != i)
        assert np.allclose(joint.sum(axis=other_axes), marginal, atol=1e-6)
