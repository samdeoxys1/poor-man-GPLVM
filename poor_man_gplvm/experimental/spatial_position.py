"""Single-regime 2D Poisson JumpLVM with separable position transitions."""

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import softmax

from .. import fit_tuning_helper as tuning
from ..core_2d import generate_basis_nd


@dataclass(frozen=True)
class PositionPrior:
    innovation_sd: float | tuple[float, float]
    persistence: float = 1.0
    center: tuple[float, float] = (0.0, 0.0)
    initial_sd: float | None = None

    def discrete(self, axes):
        """Return source-by-destination transitions and a distribution at segment starts."""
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
            transitions.append(softmax(-0.5 * residual**2, axis=1))
            if self.initial_sd is None:
                initial.append(np.ones(len(axis)) / len(axis))
            else:
                initial.append(softmax(-0.5 * ((axis - center) / self.initial_sd) ** 2))
        return (*transitions, np.outer(*initial))


@jax.jit
def smooth_position(log_likelihood, starts, kx, ky, initial):
    """Forward–backward over independent rectangular grids, resetting at gaps."""
    def forward(previous, inputs):
        observation, restart = inputs
        predicted = kx.T @ previous @ ky
        predicted = jnp.where(restart, initial, predicted)
        # Scale by the best emission with nonzero prior mass.
        log_joint = observation + jnp.log(predicted)
        log_scale = jax.scipy.special.logsumexp(log_joint)
        filtered = jnp.exp(log_joint - log_scale)
        return filtered, (filtered, log_scale)

    def backward(carry, inputs):
        next_beta, next_observation, next_restarts = carry
        filtered, observation, restart = inputs
        log_weight = next_observation + jnp.log(next_beta)
        max_weight = jnp.max(log_weight)
        weight = jnp.exp(log_weight - max_weight)
        beta = kx @ weight @ ky.T
        beta = jnp.where(next_restarts, jnp.ones_like(beta), beta)
        beta /= jnp.max(beta)
        smoothed = beta * filtered
        smoothed /= smoothed.sum()
        return (beta, observation, restart), smoothed

    _, (filtered, log_scales) = jax.lax.scan(forward, initial, (log_likelihood, starts))
    tail = (jnp.ones_like(initial), jnp.zeros_like(initial), jnp.array(True))
    _, smoothed = jax.lax.scan(backward, tail, (filtered, log_likelihood, starts), reverse=True)
    return smoothed, log_scales.sum()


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


def initial_coefficients(counts, basis, seed):
    """Initialize the bias from mean spike counts and break exact map symmetry."""
    rng = np.random.default_rng(seed)
    coefficient_shape = (basis.shape[1], counts.shape[1])
    coefficients = rng.normal(scale=0.01, size=coefficient_shape).astype(np.float32)
    coefficients[0] = np.log(np.expm1(np.maximum(counts.mean(axis=0), 1e-5)))
    return jnp.asarray(coefficients)


def fit_position(
    counts, coordinates, axes, starts, prior, *,
    tuning_width, coefficient_std=1.0, n_iterations=20, m_steps=200,
    seed=0, progress=None,
):
    """Fit the single-regime model with the existing Poisson M-step.

    Positions and tuning_width use the same physical units as the grid centers.
    Starts identify the first sample and the first sample after each time gap.
    The returned posterior uses C-order flattening of (x, y) bins.
    """
    if counts.ndim != 2 or coordinates.shape != (len(counts), 2):
        raise ValueError("Expected a count matrix and one x/y pair per time bin.")
    if len(axes) != 2 or starts.shape != (len(counts),) or not starts[0]:
        raise ValueError("Expected a 2D grid and a reset flag at the first time bin.")
    if min(tuning_width, coefficient_std, n_iterations, m_steps) <= 0:
        raise ValueError("Fit widths and iteration budgets must be positive.")
    shape = tuple(len(axis) for axis in axes)
    stride = np.array([np.median(np.diff(axis)) for axis in axes])
    # The existing RBF uses exp(-d² / width²); tuning_width is the GP sigma.
    basis = generate_basis_nd(np.sqrt(2) * tuning_width / stride, shape)
    kx, ky, initial = (jnp.asarray(x, dtype=jnp.float32) for x in prior.discrete(axes))
    starts = jnp.asarray(starts, dtype=bool)
    observations = jnp.asarray(counts, dtype=jnp.float32)
    coefficients = initial_coefficients(counts, basis, seed)
    optimize, initialize_optimizer = tuning.make_adam_runner(
        tuning.poisson_m_step_objective, step_size=0.03, maxiter=max(m_steps, 6), tol=0.0,
    )
    optimizer_state = initialize_optimizer(coefficients)
    hyperparameters = {"param_prior_std": coefficient_std}
    spikes, occupancy = tracked_statistics(coordinates, axes, counts)
    factorial = jax.scipy.special.gammaln(observations + 1).sum()
    history = []
    for iteration in range(1, n_iterations + 1):
        begin = time.monotonic()
        result = optimize(coefficients, optimizer_state, hyperparameters, basis, spikes, occupancy)
        coefficients = result["params"]
        optimizer_state = result["opt_state"]
        rate = tuning.get_tuning_softplus(coefficients, basis)
        log_likelihood = observations @ jnp.log(jnp.maximum(rate, 1e-30)).T - rate.sum(axis=1)
        posterior, evidence = smooth_position(
            log_likelihood.reshape((-1, *shape)), starts, kx, ky, initial
        )
        posterior = posterior.reshape((len(counts), -1))
        evidence = float(evidence - factorial)
        if not np.isfinite(evidence):
            raise FloatingPointError(f"Nonfinite likelihood at outer iteration {iteration}.")
        history.append(evidence)
        if progress:
            progress(iteration, evidence, float(result["final_error"]), time.monotonic() - begin)
        if iteration < n_iterations:
            spikes, occupancy = tuning.get_statistics(jnp.log(posterior), observations)

    return np.asarray(posterior), np.asarray(rate), np.asarray(history)
