"""Validate the separable spatial smoother with exhaustive path enumeration."""

from itertools import product

import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from poor_man_gplvm.experimental.spatial_position import PositionPrior, smooth_position


def test_separable_filter_equals_full_path_enumeration_with_a_gap():
    axes = (np.array([-1.0, 0.2]), np.array([0.0, 0.3, 0.8]))
    prior = PositionPrior(0.4, 0.63, center=(0.1, 0.2), initial_sd=0.8)
    kx, ky, p0 = prior.discrete(axes)
    transition = np.kron(kx, ky)
    emissions = np.random.default_rng(4).normal(size=(5, 6))
    starts = np.array([True, False, False, True, False])
    expected = np.zeros_like(emissions)
    expected_evidence = 0.0
    for start, stop in ((0, 3), (3, 5)):
        paths = np.array(list(product(range(6), repeat=stop-start)))
        scores = np.log(p0.ravel()[paths[:, 0]])
        scores += emissions[np.arange(start, stop), paths].sum(axis=1)
        scores += np.log(transition[paths[:, :-1], paths[:, 1:]]).sum(axis=1)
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
