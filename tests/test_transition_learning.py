"""Reference posterior counts and an ordinary-fit baseline for the experimental EM."""
import itertools

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from poor_man_gplvm import PoissonGPLVMJump1D
from poor_man_gplvm.experimental.transition_learning import fit_transition_em


def test_exact_map_update_includes_initial_edge_and_grid_edges():
    n_bins = 3
    model = PoissonGPLVMJump1D(n_neuron=1, n_latent_bin=n_bins, movement_variance=3.,
                               p_move_to_jump=.3, p_jump_to_move=.2)
    rates = np.array([.25, .9, 2.5])
    model.tuning = jnp.array(rates[:, None])
    y = np.array([0., 1., 4.])
    walk = np.asarray(model.latent_transition_kernel_l)
    dynamics = np.asarray(model.dynamics_transition_kernel)
    # Enumerate the uniform initial hidden state plus all three emitting states.
    states = list(itertools.product(range(2), range(n_bins)))
    counts = np.zeros((2, 2, n_bins, n_bins))
    total = 0.
    for path in itertools.product(states, repeat=1 + len(y)):
        weight = 1 / len(states)
        edges = []
        for t, ((old, i), (new, j)) in enumerate(zip(path, path[1:])):
            edges.append((old, new, i, j))
            weight *= dynamics[old, new] * walk[new, i, j] * np.exp(-rates[j]) * rates[j] ** y[t]
        total += weight
        for edge in edges:
            counts[edge] += weight
    counts /= total
    np.testing.assert_allclose(counts.sum(), len(y))
    regime = counts.sum(axis=(2, 3))
    expected_entry = (regime[0, 1] + .02) / (regime[0].sum() + 2)
    expected_exit = (regime[1, 0] + 1.) / (regime[1].sum() + 2)
    d2 = np.subtract.outer(np.arange(n_bins), np.arange(n_bins)) ** 2
    move = counts[:, 0].sum(axis=0)

    def negative_log_posterior(log_variance):
        v = np.exp(log_variance)
        log_kernel = -d2 / (2 * v)
        log_kernel -= logsumexp(log_kernel, axis=1, keepdims=True)
        return -np.sum(move * log_kernel) + 4 * log_variance + 2 / v

    optimum = minimize_scalar(negative_log_posterior, bounds=(-9, 9), method='bounded')
    # Archived Poisson fits predate the optional tuning smoothness penalty.
    del model.smoothness_penalty
    result = fit_transition_em(model, y[:, None], n_iter=2, freeze_tuning=True, n_time_per_chunk=2)
    np.testing.assert_allclose([model.movement_variance, model.p_move_to_jump, model.p_jump_to_move],
                               [np.exp(optimum.x), expected_entry, expected_exit], rtol=1e-5)
    np.testing.assert_allclose(model.tuning[:, 0], rates)
    # The reported posterior must be a decode under the newly fitted kernels.
    check = model.decode_latent(y[:, None])
    np.testing.assert_allclose(result["log_marginal"], check["log_marginal_final"], rtol=1e-5)


def test_fixed_transition_joint_fit_matches_stock():
    settings = dict(n_neuron=2, n_latent_bin=5, movement_variance=.7,
                    p_move_to_jump=.08, p_jump_to_move=.6)
    stock = PoissonGPLVMJump1D(**settings)
    experimental = PoissonGPLVMJump1D(**settings)
    y = jnp.array([[0., 1.], [1., 0.], [3., 1.], [2., 0.], [1., 1.]])
    common = dict(n_iter=3, m_step_maxiter=8, n_time_per_chunk=3)
    reference = stock.fit_em(y, verboase=False, **common)
    fit = fit_transition_em(experimental, y, learn_transitions=False, **common)
    for name in ("params", "posterior_latent_marg", "posterior_dynamics_marg", "log_marginal"):
        np.testing.assert_allclose(fit[name], reference[name], rtol=2e-5, atol=1e-6)
