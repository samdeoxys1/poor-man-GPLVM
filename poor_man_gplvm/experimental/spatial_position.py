"""Single-regime 2D Poisson JumpLVM with separable position transitions."""

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import log_softmax

from .. import fit_tuning_helper as tuning
from ..core_2d import generate_basis_nd


@dataclass(frozen=True)
class PositionPrior:
    innovation_sd: float | tuple[float, float]
    persistence: float = 1.0
    center: tuple[float, float] = (0.0, 0.0)
    initial_sd: float | None = None

    def log_discrete(self, axes):
        """Return log transition matrices and a log distribution at segment starts."""
        innovation = np.broadcast_to(self.innovation_sd, (2,))
        if np.any(innovation <= 0) or not 0 <= self.persistence <= 1:
            raise ValueError("Invalid Gaussian position prior.")
        if self.initial_sd is not None and self.initial_sd <= 0:
            raise ValueError("Initial standard deviation must be positive.")
        transitions = []
        initial = []
        for axis, center, step_sd in zip(axes, self.center, innovation):
            mean = center + self.persistence * (axis - center)
            residual = (axis[None, :] - mean[:, None]) / step_sd
            transitions.append(log_softmax(-0.5 * residual**2, axis=1))
            if self.initial_sd is None:
                initial.append(np.full(len(axis), -np.log(len(axis))))
            else:
                initial.append(log_softmax(-0.5 * ((axis - center) / self.initial_sd) ** 2))
        return (*transitions, np.add.outer(*initial))


def project_log_weights(weights, kx, ky):
    """Move unnormalized log weights from source to destination grid cells."""
    x = jax.scipy.special.logsumexp(weights[:, None, :] + kx[:, :, None], axis=0)
    return jax.scipy.special.logsumexp(x[:, :, None] + ky[None, :, :], axis=1)


@jax.jit
def smooth_position(log_likelihood, starts, kx, ky, initial):
    """Forward–backward in log space, resetting at gaps."""
    def forward(previous, inputs):
        observation, restart = inputs
        predicted = project_log_weights(previous, kx, ky)
        predicted = jnp.where(restart, initial, predicted)
        joint = observation + predicted
        log_scale = jax.scipy.special.logsumexp(joint)
        filtered = joint - log_scale
        return filtered, (filtered, log_scale)

    def backward(carry, inputs):
        next_beta, next_observation, next_restarts = carry
        filtered, observation, restart = inputs
        beta = project_log_weights(next_beta + next_observation, kx.T, ky.T)
        beta = jnp.where(next_restarts, jnp.zeros_like(beta), beta)
        beta -= jnp.max(beta)
        joint = beta + filtered
        smoothed = jnp.exp(joint - jax.scipy.special.logsumexp(joint))
        return (beta, observation, restart), smoothed

    _, (filtered, log_scales) = jax.lax.scan(forward, initial, (log_likelihood, starts))
    tail = (jnp.zeros_like(initial), jnp.zeros_like(initial), jnp.array(True))
    _, smoothed = jax.lax.scan(backward, tail, (filtered, log_likelihood, starts), reverse=True)
    return smoothed, log_scales.sum()


def decode_position_rates(counts, rate, axes, starts, prior):
    """Decode position with fixed firing rates, including across new time bins."""
    kx, ky, initial = (jnp.asarray(a, dtype=jnp.float32) for a in prior.log_discrete(axes))
    counts = jnp.asarray(counts, dtype=jnp.float32)
    rate = jnp.asarray(rate, dtype=jnp.float32)
    log_rate = jnp.log(jnp.maximum(rate, 1e-30))
    log_likelihood = counts @ log_rate.T - rate.sum(axis=1)
    posterior, evidence = smooth_position(
        log_likelihood.reshape((-1, *tuple(map(len, axes)))), jnp.asarray(starts), kx, ky, initial
    )
    constant = jax.scipy.special.gammaln(counts + 1).sum()
    return np.asarray(posterior.reshape((len(counts), -1))), float(evidence - constant)


def tracked_statistics(coordinates, axes, counts):
    """Accumulate the first map update from spatial bins of measured positions."""
    indices = []
    for dim, axis in enumerate(axes):
        internal_edges = (axis[:-1] + axis[1:]) / 2
        indices.append(np.searchsorted(internal_edges, coordinates[:, dim]))
    occupancy_bins = np.ravel_multi_index(indices, tuple(map(len, axes)))
    n_states = np.prod(tuple(map(len, axes)))
    spikes = np.zeros((n_states, counts.shape[1]), dtype=np.float32)
    np.add.at(spikes, occupancy_bins, counts)
    return jnp.asarray(spikes), jnp.asarray(np.bincount(occupancy_bins, minlength=n_states))


def gp_log_rate_basis(axes, width, variance, nugget):
    """LMT-style GP interpolation at the grid centers with a separate bias."""
    states = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)
    squared_distance = ((states[:, None] - states[None, :]) ** 2).sum(axis=2)
    kernel = variance * np.exp(-0.5 * squared_distance / width**2)
    covariance = kernel + variance * nugget * np.eye(len(states))
    precision = np.linalg.solve(covariance, np.eye(len(states)))
    interpolation = kernel @ precision
    interpolation -= interpolation.mean(axis=1, keepdims=True)
    return (jnp.asarray(np.column_stack((np.ones(len(states)), interpolation)), dtype=jnp.float32),
            jnp.asarray(precision, dtype=jnp.float32))


def gp_log_rate_objective(coefficients, penalties, basis, spikes, occupancy):
    log_rate = basis @ coefficients
    neg_log_likelihood = (occupancy[:, None] * jnp.exp(log_rate) - spikes * log_rate).sum()
    mapped = coefficients[1:] - coefficients[1:].mean(axis=0)
    quadratic = 0.5 * (mapped * (penalties["precision"] @ mapped)).sum()
    sparse = penalties["l1"] * jnp.abs(mapped).sum()
    return neg_log_likelihood + quadratic + sparse


def initial_coefficients(counts, basis, seed, emission):
    """Initialize the bias from mean spike counts and break exact map symmetry."""
    rng = np.random.default_rng(seed)
    coefficient_shape = (basis.shape[1], counts.shape[1])
    coefficients = rng.normal(scale=0.01, size=coefficient_shape).astype(np.float32)
    mean_rate = np.maximum(counts.mean(axis=0), 1e-5)
    coefficients[0] = np.log(np.expm1(mean_rate) if emission == "softplus" else mean_rate)
    return jnp.asarray(coefficients)


def fit_position(
    counts, coordinates, axes, starts, prior, *,
    tuning_width, coefficient_std=1.0, n_iterations=20, m_steps=200,
    seed=0, progress=None, emission="softplus",
    gp_variance=0.1, gp_nugget=1.0, gp_l1=1.0,
    start_coefficients=None, checkpoint=None,
):
    """Fit the single-regime model with the existing Poisson M-step.

    Positions and tuning_width use the same physical units as the grid centers.
    Starts identify the first sample and the first sample after each time gap.
    The returned posterior uses C-order flattening of (x, y) bins.
    Warm starts initialize the fit from the given tuning coefficients and their
    latent posterior. A checkpoint callback receives the iteration, coefficients,
    and rates. For warm starts it also receives iteration zero, before any update.
    """
    if counts.ndim != 2 or coordinates.shape != (len(counts), 2):
        raise ValueError("Expected a count matrix and one x/y pair per time bin.")
    if len(axes) != 2 or starts.shape != (len(counts),) or not starts[0]:
        raise ValueError("Expected a 2D grid and a reset flag at the first time bin.")
    if min(tuning_width, coefficient_std, n_iterations, m_steps) <= 0:
        raise ValueError("Fit widths and iteration budgets must be positive.")
    shape = tuple(len(axis) for axis in axes)
    stride = np.array([np.median(np.diff(axis)) for axis in axes])
    if emission == "softplus":
        # The existing RBF uses exp(-d² / width²); tuning_width is the GP sigma.
        basis = generate_basis_nd(np.sqrt(2) * tuning_width / stride, shape)
        objective = tuning.poisson_m_step_objective
        hyperparameters = {"param_prior_std": coefficient_std}
    elif emission == "gp-log-rate":
        basis, precision = gp_log_rate_basis(axes, tuning_width, gp_variance, gp_nugget)
        objective = gp_log_rate_objective
        hyperparameters = {"precision": precision, "l1": gp_l1}
    else:
        raise ValueError(f"Unknown emission: {emission!r}.")
    kx, ky, initial = (jnp.asarray(x, dtype=jnp.float32) for x in prior.log_discrete(axes))
    starts = jnp.asarray(starts, dtype=bool)
    observations = jnp.asarray(counts, dtype=jnp.float32)
    if start_coefficients is None:
        coefficients = initial_coefficients(counts, basis, seed, emission)
    else:
        coefficients = jnp.asarray(start_coefficients, dtype=jnp.float32)
        if coefficients.shape != (basis.shape[1], observations.shape[1]):
            raise ValueError("Warm-start coefficients must match the tuning basis and cells.")
    optimize, initialize_optimizer = tuning.make_adam_runner(
        objective, step_size=0.03, maxiter=max(m_steps, 6), tol=0.0,
    )
    optimizer_state = initialize_optimizer(coefficients)
    def infer(coefficients):
        if emission == "softplus":
            rate = tuning.get_tuning_softplus(coefficients, basis)
            log_rate = jnp.log(jnp.maximum(rate, 1e-30))
        else:
            log_rate = basis @ coefficients
            rate = jnp.exp(log_rate)
        log_likelihood = observations @ log_rate.T - rate.sum(axis=1)
        posterior, evidence = smooth_position(
            log_likelihood.reshape((-1, *shape)), starts, kx, ky, initial
        )
        return rate, posterior.reshape((len(counts), -1)), evidence

    if start_coefficients is None:
        spikes, occupancy = tracked_statistics(coordinates, axes, counts)
    else:
        rate, posterior, _ = infer(coefficients)
        if checkpoint:
            checkpoint(0, coefficients, rate)
        spikes, occupancy = tuning.get_statistics(jnp.log(posterior), observations)
    factorial = jax.scipy.special.gammaln(observations + 1).sum()
    history = []
    for iteration in range(1, n_iterations + 1):
        begin = time.monotonic()
        result = optimize(coefficients, optimizer_state, hyperparameters, basis, spikes, occupancy)
        coefficients = result["params"]
        optimizer_state = result["opt_state"]
        rate, posterior, evidence = infer(coefficients)
        if checkpoint:
            checkpoint(iteration, coefficients, rate)
        evidence = float(evidence - factorial)
        if not np.isfinite(evidence):
            raise FloatingPointError(f"Nonfinite likelihood at outer iteration {iteration}.")
        history.append(evidence)
        if progress:
            progress(iteration, evidence, float(result["final_error"]), time.monotonic() - begin)
        if iteration < n_iterations:
            spikes, occupancy = tuning.get_statistics(jnp.log(posterior), observations)

    return np.asarray(posterior), np.asarray(rate), np.asarray(history)
