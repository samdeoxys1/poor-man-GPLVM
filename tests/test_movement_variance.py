"""Compatibility checks for the change from RBF width to Gaussian variance."""

import pickle

import jax.numpy as jnp
import numpy as np
import pytest

from poor_man_gplvm import (
    GaussianGPLVM1D, GaussianGPLVMJump1D, GaussianGPLVMJump2D,
    PoissonGPLVM1D, PoissonGPLVMJump1D, PoissonGPLVMJump2D,
)
from poor_man_gplvm import gp_kernel as kernels


def legacy_walk(n_bins, width):
    distances = np.subtract.outer(np.arange(n_bins), np.arange(n_bins))
    weights = np.exp(-(distances / width) ** 2)
    return weights / weights.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("width", [1., 2.5, 30.])
def test_converted_kernel_matches_every_old_row(width):
    bins = jnp.arange(8)
    variance = width**2 / 2
    expected = legacy_walk(8, width)
    jump, _, _, _ = kernels.create_transition_prob_1d(bins, jnp.arange(2), variance)
    continuous, _ = kernels.create_transition_prob_latent_1d(bins, variance)
    for actual in (continuous, jump[0]):
        np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=1e-8)
    np.testing.assert_allclose(jump[1], np.full((8, 8), 1 / 8))


def test_default_and_per_axis_variances():
    grid = (3, 4)
    default, _ = kernels.create_transition_prob_latent_nd(grid)
    different, _ = kernels.create_transition_prob_latent_nd(grid, [0.5, 4.5])
    np.testing.assert_allclose(default, np.kron(legacy_walk(3, 1), legacy_walk(4, 1)), rtol=1e-6)
    np.testing.assert_allclose(different, np.kron(legacy_walk(3, 1), legacy_walk(4, 3)), rtol=1e-6)


@pytest.mark.parametrize("model_type", [
    PoissonGPLVM1D, PoissonGPLVMJump1D, PoissonGPLVMJump2D,
    GaussianGPLVM1D, GaussianGPLVMJump1D, GaussianGPLVMJump2D,
])
def test_unmarked_model_pickle_converts_exactly_once(model_type):
    is_nd = model_type in (PoissonGPLVMJump2D, GaussianGPLVMJump2D)
    grid = {"n_latent_bin_per_dim": (3, 4)} if is_nd else {"n_latent_bin": 4}
    model = model_type(n_neuron=2, **grid)
    np.testing.assert_allclose(model.movement_variance, 0.5)
    del model.movement_variance_units
    model.movement_variance = np.array([1., 3.]) if is_nd else 3.
    if is_nd:
        model.movement_variance_per_dim = np.array([2., 4.])
    restored = pickle.loads(pickle.dumps(model))
    for fit in (restored, pickle.loads(pickle.dumps(restored))):
        assert fit.movement_variance_units == "bins_squared"
        np.testing.assert_allclose(fit.movement_variance, [0.5, 4.5] if is_nd else 4.5)
        if is_nd:
            np.testing.assert_allclose(fit.movement_variance_per_dim, [2., 8.])


def test_converted_walk_reproduces_decode_with_fixed_tuning():
    model = PoissonGPLVMJump1D(n_neuron=2, n_latent_bin=4, movement_variance=4.5)
    spikes = jnp.array([[0., 2.], [1., 1.], [4., 0.], [0., 1.]])
    tuning = jnp.array([[0.2, 2.], [1., 0.5], [3., 0.3], [1., 1.5]])
    old = model.decode_latent(spikes, tuning=tuning, custom_transition_kernel=jnp.array(legacy_walk(4, 3.)))
    new = model.decode_latent(spikes, tuning=tuning)
    for name in ("posterior_all", "log_marginal_final"):
        np.testing.assert_allclose(new[name], old[name], rtol=3e-6, atol=1e-7)
