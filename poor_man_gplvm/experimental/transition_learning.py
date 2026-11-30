"""MAP estimation of the three transition parameters of the 1D Poisson JumpLVM."""

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
import numpy as np
from scipy.optimize import brentq

from poor_man_gplvm import fit_tuning_helper, gp_kernel
from poor_man_gplvm.core import PoissonGPLVMJump1D


@jax.jit
def _transition_counts(log_counts, log_first_posterior, log_walk, log_switch):
    """Include the edge from the filter's uniform hidden state before observation 0."""
    # Under the uniform initial distribution, conditioning the predecessor on
    # its successor just normalizes the transition probabilities over predecessors.
    log_edge = log_switch[:, :, None, None] + log_walk[None, :, :, :]
    log_predecessor = log_edge - logsumexp(log_edge, axis=(0, 2), keepdims=True)
    first_edge = jnp.exp(log_predecessor + log_first_posterior[None, :, None, :])
    counts = jnp.exp(log_counts) + first_edge
    return counts.sum(axis=(2, 3)), counts[:, 0].sum(axis=0)


def _fit_variance(move_counts, squared_distances, prior_mode):
    """Find the unique inverse-gamma MAP under the row-normalized finite-grid walk."""
    # InvGamma(shape=3, scale=4*mode). Multiplying the score by 2v²
    # gives a strictly decreasing score with a positive root: each row's
    # expected squared displacement increases with v, as does 8v.
    row_totals = move_counts.sum(axis=1)
    target = np.sum(move_counts * squared_distances) + 8.0 * prior_mode

    def score(variance):
        if variance == 0:
            return target
        weights = np.exp(-squared_distances / (2.0 * variance))
        row_msd = (weights * squared_distances).sum(axis=1) / weights.sum(axis=1)
        return target - 8.0 * variance - row_totals @ row_msd

    return brentq(score, 0.0, target / 8.0)


def fit_transition_em(model, y, *, n_iter=20, freeze_tuning=False,
                      learn_transitions=True, movement_variance=None,
                      p_move_to_jump=None, p_jump_to_move=None,
                      movement_prior_mode=0.5, key=None, log_posterior_init=None,
                      n_time_per_chunk=10000, hyperparam=None,
                      m_step_step_size=0.01, m_step_maxiter=1000, m_step_tol=1e-6):
    """Fit one contiguous spike-count sequence; update the supplied model in place.

    The move variance (bins squared per observation interval) has an inverse-gamma
    prior of shape 3 and mode `movement_prior_mode`. Scale this mode with the
    interval when the sampling rate changes. The switch probabilities have Beta
    priors with modes .01 (move to jump) and .5 (jump to move), each equivalent
    to two transition pseudocounts in a posterior-mode update.

    Each iteration runs one smoother. The first decodes with the starting
    transition parameters, then up to n_iter-1 updates use the preceding
    smoother's expected counts. Every history entry and returned posterior
    therefore correspond to the parameters reported at that iteration.
    A frozen-tuning fit uses model.tuning directly. A joint fit uses the stock
    tuning M-step with model.params and the supplied initial log position
    posterior (or the stock random initial posterior). Timing comparisons with
    fit_em should use identical data, initial posterior, and Adam settings.
    """
    if not isinstance(model, PoissonGPLVMJump1D) or model.custom_transition_kernel is not None:
        raise ValueError("Expected a 1D Poisson JumpLVM with its Gaussian movement kernel")
    if n_iter < 1 or n_time_per_chunk < 1:
        raise ValueError("n_iter and n_time_per_chunk must be positive")
    y = jnp.asarray(getattr(y, 'd', y), dtype=model.tuning.dtype)
    if y.ndim != 2 or y.shape[0] == 0 or y.shape[1] != model.n_neuron:
        raise ValueError("y must be a nonempty time-by-neuron count matrix")

    variance = float(model.movement_variance if movement_variance is None else movement_variance)
    entry = float(model.p_move_to_jump if p_move_to_jump is None else p_move_to_jump)
    exit_prob = float(model.p_jump_to_move if p_jump_to_move is None else p_jump_to_move)
    if not (np.isfinite(variance) and variance > 0 and np.isfinite(movement_prior_mode) and movement_prior_mode > 0):
        raise ValueError("Movement variance and prior mode must be finite and positive")
    if not (0 < entry < 1 and 0 < exit_prob < 1):
        raise ValueError("Initial switch probabilities must be strictly between zero and one")

    params, tuning = model.params, model.tuning
    hp = dict(hyperparam or {})
    if set(hp) - {"param_prior_std", "smoothness_penalty"}:
        raise ValueError("Set transition parameters explicitly and configure the tuning basis on the model")
    hp.setdefault("param_prior_std", model.param_prior_std)
    hp.setdefault("smoothness_penalty", getattr(model, "smoothness_penalty", 0.0))
    if not freeze_tuning:
        if log_posterior_init is None:
            key = jax.random.PRNGKey(0) if key is None else key
            log_posterior_init, _ = model.init_latent_posterior(len(y), key)
        log_position = jnp.asarray(log_posterior_init)
        if log_position.shape != (len(y), model.n_latent_bin):
            raise ValueError("Initial log position posterior must have shape (time, latent bins)")
        objective = (fit_tuning_helper.poisson_m_step_objective_smoothness
                     if getattr(model, 'basis_type', 'rbf') == 'bspline' else fit_tuning_helper.poisson_m_step_objective)
        model.adam_runner, model.opt_state_init_fun = fit_tuning_helper.make_adam_runner(
            objective, m_step_step_size, maxiter=m_step_maxiter, tol=m_step_tol)
        opt_state = model.opt_state_init_fun(params)

    coordinates = np.asarray(model.possible_latent_bin, dtype=float)
    squared_distances = np.subtract.outer(coordinates, coordinates) ** 2
    history = []
    for iteration in range(n_iter):
        if iteration == 0 or learn_transitions:
            walk, log_walk, switch, log_switch = gp_kernel.create_transition_prob_1d(
                model.possible_latent_bin, model.possible_dynamics, variance, entry, exit_prob)
        if not freeze_tuning:
            m_step = model.m_step(params, y, log_position, model.tuning_basis, hp, opt_state)
            params, opt_state = m_step["params"], m_step["opt_state"]
            tuning = model.get_tuning(params, hp, model.tuning_basis)

        log_post, log_likelihood, _, _, log_counts, _ = model._decode_latent(
            y, tuning, hp, log_walk, log_switch, model.ma_neuron_default, model.ma_latent_default,
            n_time_per_chunk=n_time_per_chunk)
        history.append(dict(movement_variance=variance, p_move_to_jump=entry,
                            p_jump_to_move=exit_prob, log_marginal=float(log_likelihood)))
        if iteration + 1 < n_iter:
            if not freeze_tuning:
                log_position = logsumexp(log_post, axis=1)
            if learn_transitions:
                regime_counts, move_counts = _transition_counts(log_counts, log_post[0], log_walk, log_switch)
                regime_counts = np.asarray(regime_counts, dtype=float)
                entry = (regime_counts[0, 1] + 0.02) / (regime_counts[0].sum() + 2.0)
                exit_prob = (regime_counts[1, 0] + 1.0) / (regime_counts[1].sum() + 2.0)
                variance = _fit_variance(np.asarray(move_counts, dtype=float), squared_distances,
                                         movement_prior_mode)

    model.movement_variance, model.p_move_to_jump, model.p_jump_to_move = variance, entry, exit_prob
    model.latent_transition_kernel_l, model.log_latent_transition_kernel_l = walk, log_walk
    model.dynamics_transition_kernel, model.log_dynamics_transition_kernel = switch, log_switch
    model.params, model.tuning, model.log_marginal_final = params, tuning, log_likelihood
    posterior = np.exp(np.asarray(log_post))
    return dict(params=params, tuning=tuning, history=history, log_marginal=float(log_likelihood),
                log_posterior_final=log_post, posterior_dynamics_marg=posterior.sum(axis=2),
                posterior_latent_marg=posterior.sum(axis=1))
