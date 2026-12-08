"""Validate the separable spatial smoother with exhaustive path enumeration."""

from itertools import product

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from poor_man_gplvm.experimental.spatial_position import PositionPrior, smooth_position


def test_separable_filter_equals_full_path_enumeration_with_a_gap():
    axes = (np.array([-1.0, 0.2]), np.array([0.0, 0.3, 0.8]))
    prior = PositionPrior(0.4, 0.63, center=(0.1, 0.2), initial_sd=0.8)
    kx, ky, p0 = prior.log_discrete(axes)
    transition = np.add.outer(kx, ky).transpose(0, 2, 1, 3).reshape(6, 6)
    emissions = np.random.default_rng(4).normal(size=(5, 6))
    starts = np.array([True, False, False, True, False])
    expected = np.zeros_like(emissions)
    expected_evidence = 0.0
    for start, stop in ((0, 3), (3, 5)):
        paths = np.array(list(product(range(6), repeat=stop-start)))
        scores = p0.ravel()[paths[:, 0]]
        scores += emissions[np.arange(start, stop), paths].sum(axis=1)
        scores += transition[paths[:, :-1], paths[:, 1:]].sum(axis=1)
        evidence = logsumexp(scores)
        expected_evidence += evidence
        prob = np.exp(scores-evidence)
        for offset, i in enumerate(range(start, stop)):
            expected[i] = np.bincount(paths[:, offset], weights=prob, minlength=6)
    posterior, evidence = smooth_position(
        jnp.asarray(emissions.reshape(5, 2, 3)), jnp.asarray(starts),
        jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(p0),
    )
    np.testing.assert_allclose(np.asarray(posterior).reshape(5, 6), expected, atol=1e-6)
    np.testing.assert_allclose(evidence, expected_evidence, atol=1e-6)

def test_extreme_spike_evidence_retains_finite_posteriors():
    axes = (np.array([-1.0, 0.0, 1.0]), np.array([0.0, 1.0]))
    kx, ky, p0 = PositionPrior(0.025).log_discrete(axes)
    emissions = np.full((4, 3, 2), -2000.0, dtype=np.float32)
    emissions[0, 0, 0] = emissions[1, 2, 1] = emissions[2, 0, 1] = emissions[3, 2, 0] = 0
    posterior, evidence = smooth_position(
        jnp.asarray(emissions), jnp.array([True, False, False, False]),
        jnp.asarray(kx), jnp.asarray(ky), jnp.asarray(p0),
    )
    assert np.isfinite(evidence)
    np.testing.assert_allclose(posterior.sum(axis=(1, 2)), np.ones(4), atol=1e-4)


def test_spatial_gp_map_fit_and_fixed_rate_decode():
    from poor_man_gplvm.experimental.spatial_position import decode_position_rates, fit_position

    axes = (np.array([-0.4, 0.0, 0.4]), np.array([-0.2, 0.2]))
    tracked = np.array([[-0.4, -0.2], [0.0, 0.2], [0.4, 0.2], [0.4, 0.2]])
    counts = np.array([[2, 0], [1, 2], [0, 1], [0, 2]], dtype=np.uint8)
    starts = np.array([True, False, False, False])
    prior = PositionPrior(0.2)
    posterior, rate, evidence = fit_position(
        counts, tracked, axes, starts, prior, tuning_width=0.25, n_iterations=2,
        m_steps=12, emission="gp-log-rate",
    )
    decoded, log_evidence = decode_position_rates(counts, rate, axes, starts, prior)
    np.testing.assert_allclose(posterior.sum(axis=1), np.ones(len(counts)), atol=1e-6)
    np.testing.assert_allclose(posterior, decoded, atol=1e-6)
    np.testing.assert_allclose(log_evidence, evidence[-1], atol=1e-5)
