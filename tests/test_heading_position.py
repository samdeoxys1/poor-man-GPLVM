"""Check that the circular measurement and grouped Poisson math remain exact."""

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from poor_man_gplvm.experimental.heading_position import (
    RELEASE_HEADING_LENGTH,
    circular_heading_basis,
    decode_emissions,
    heading_design,
)
from poor_man_gplvm.experimental.spatial_position import PositionPrior


def test_circular_basis_and_lookup_wrap():
    angles = np.array([-np.pi, -.8, .3, np.pi, np.nan])
    design = heading_design(angles, 0., "circular-release")
    assert design.indices[0] == design.indices[3]
    assert design.indices[4] == 0
    np.testing.assert_array_equal(design.basis[0], np.zeros(design.basis.shape[1]))
    np.testing.assert_allclose(
        circular_heading_basis(angles[:-1], RELEASE_HEADING_LENGTH),
        circular_heading_basis(angles[:-1] + 2 * np.pi, RELEASE_HEADING_LENGTH),
        atol=1e-12,
    )
    binary = heading_design(np.array([0., np.pi, np.nan]), 0., "binary")
    np.testing.assert_array_equal(binary.indices, [2, 1, 0])
    np.testing.assert_allclose(binary.basis[1], -binary.basis[2])


def test_grouped_emission_matches_direct_poisson_and_enumerated_paths():
    counts = np.array([[2., 1.], [0., 1.], [1., 1.]])
    spatial_rate = np.array([[2., .4], [.5, 1.2]])
    gain = np.array([[.7, 1.6], [1.1, .6]])
    group = np.array([0, 1, 0])
    log_gain = np.log(gain)
    axes = (np.array([0., .12]), np.array([0.]))
    kx, ky, initial = PositionPrior((.06, .03)).log_discrete(axes)
    actual, evidence = decode_emissions(
        jnp.asarray(counts), jnp.asarray(np.log(spatial_rate)), jnp.asarray(log_gain),
        jnp.asarray(group), jnp.array([True, False, False]), tuple(map(jnp.asarray, (kx, ky, initial))),
        (2, 1),
    )
    rates = spatial_rate[None, :, :] * gain[group, None, :]
    direct = np.sum(counts[:, None, :] * np.log(rates) - rates, axis=2)
    paths = np.array(list(np.ndindex((2, 2, 2))))
    scores = initial[paths[:, 0], 0] + direct[np.arange(3), paths].sum(axis=1)
    scores += kx[paths[:, :-1], paths[:, 1:]].sum(axis=1)
    expected_score = logsumexp(scores)
    probability = np.exp(scores - expected_score)
    expected = np.stack([np.bincount(paths[:, t], probability, minlength=2) for t in range(3)])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
    np.testing.assert_allclose(evidence + np.sum(counts * log_gain[group]), expected_score, atol=1e-6)
