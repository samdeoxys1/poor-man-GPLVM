"""Single-regime grid JumpLVM with a separate observed-heading tuning term."""

from dataclasses import dataclass
import time

import jax
import jax.numpy as jnp
import numpy as np

from ..core_2d import generate_basis_nd
from ..fit_tuning_helper import make_adam_runner
from . import spatial_position as spatial

ANGLE_GRID_COUNT = 30
RELEASE_HEADING_LENGTH = 2 * np.pi / 0.5


@dataclass(frozen=True)
class HeadingDesign:
    indices: np.ndarray
    basis: np.ndarray
    angular_resolution_rad: float | None
    length_rad: float | None


def circular_heading_basis(angles, length, *, variance=0.1, nugget=1.0):
    """The released LMT wrapped-distance interpolation, in whitened coordinates."""
    anchors = -np.pi + (np.arange(ANGLE_GRID_COUNT) + 0.5) * (2 * np.pi / ANGLE_GRID_COUNT)

    def covariance(left, right):
        difference = (left[:, None] - right[None, :] + np.pi) % (2 * np.pi) - np.pi
        return variance * np.exp(-(difference / length) ** 2)

    grid_cov = covariance(anchors, anchors) + variance * nugget * np.eye(len(anchors))
    lower = np.linalg.cholesky(grid_cov)
    return np.linalg.solve(lower, covariance(np.asarray(angles), anchors).T).T


def heading_design(head, track_positive_angle, mode, *, angle_bins=360, active=None):
    head = np.asarray(head)
    if mode == "none":
        return HeadingDesign(np.zeros(len(head), dtype=int), np.zeros((1, 0), np.float32), None, None)
    valid = np.isfinite(head)
    if active is not None:
        valid &= active
    if mode == "binary":
        # Match the prior standard deviation of the release kernel's latent
        # log-rate contrast between the two antipodal headings.
        opposite = np.array([track_positive_angle, track_positive_angle + np.pi])
        antipodal = circular_heading_basis(opposite, RELEASE_HEADING_LENGTH)
        scale = np.linalg.norm(antipodal[0] - antipodal[1]) / 2
        signed = np.cos(head - track_positive_angle) >= 0
        indices = np.where(valid, 1 + signed, 0)
        return HeadingDesign(indices, np.array([[0.], [-scale], [scale]], np.float32), None, None)
    lengths = {"circular-release": RELEASE_HEADING_LENGTH, "circular-paper": 0.5}
    if mode not in lengths:
        raise ValueError(f"Unknown heading design {mode!r}")
    length = lengths[mode]
    stride = 2 * np.pi / angle_bins
    angles = -np.pi + (np.arange(angle_bins) + 0.5) * stride
    basis = circular_heading_basis(angles, length)
    # The position map already carries a cell intercept. Give the heading
    # term zero angular mean to keep that common intercept identifiable.
    basis -= basis.mean(axis=0, keepdims=True)
    safe_head = np.where(valid, head, -np.pi)
    indices = np.floor(((safe_head + np.pi) % (2 * np.pi)) / stride).astype(int) + 1
    indices = np.where(valid, np.clip(indices, 1, angle_bins), 0)
    basis = np.vstack((np.zeros((1, basis.shape[1])), basis)).astype(np.float32)
    return HeadingDesign(indices, basis, stride, length)


def poisson_block_objective(weights, basis, weighted_spikes, exposure):
    """Negative expected Poisson log likelihood and standard normal weight prior."""
    log_rate = basis @ weights
    return (exposure * jnp.exp(log_rate) - weighted_spikes * log_rate).sum() + .5 * (weights**2).sum()


def grouped_observations(counts, design, tracked, axes):
    """Cache observed heading-by-neuron counts and clamped position assignments."""
    counts = np.asarray(counts)
    heading_counts = np.zeros((len(design.basis), counts.shape[1]), dtype=np.float32)
    np.add.at(heading_counts, design.indices, counts)
    indices = [np.searchsorted((a[:-1] + a[1:]) / 2, tracked[:, d]) for d, a in enumerate(axes)]
    shape = tuple(map(len, axes))
    flat = np.ravel_multi_index(indices, shape)
    return heading_counts, flat


def decode_emissions(counts, log_spatial_rate, group_log_gain, group, starts, transition, shape):
    spatial_rate = jnp.exp(log_spatial_rate)
    spatial_cost = jnp.exp(group_log_gain) @ spatial_rate.T
    emission = counts @ log_spatial_rate.T - spatial_cost[group]
    posterior, evidence = spatial.smooth_position(emission.reshape((-1, *shape)), starts, *transition)
    return posterior.reshape((-1, spatial_rate.shape[0])), evidence


def fit_heading_position(
    counts, tracked, axes, starts, prior, design, *, tuning_width, iterations=45,
    clamp_steps=5, position_steps=140, heading_steps=100, seed=0, save_steps=(),
    progress=None,
):
    """Fit separate position and measured-heading tuning using block map updates."""
    if not 1 <= clamp_steps < iterations:
        raise ValueError("Use at least one clamped update and one free-position update.")
    started = time.perf_counter()
    shape = tuple(map(len, axes))
    stride = np.array([np.median(np.diff(axis)) for axis in axes])
    basis = generate_basis_nd(np.sqrt(2) * tuning_width / stride, shape)
    basis_heading = jnp.asarray(design.basis)
    counts_by_heading, flat = grouped_observations(counts, design, tracked, axes)
    counts_by_heading = jnp.asarray(counts_by_heading)
    counts = jnp.asarray(counts, dtype=jnp.float32)
    groups = jnp.asarray(design.indices)
    starts = jnp.asarray(starts)
    transition = tuple(jnp.asarray(t, dtype=jnp.float32) for t in prior.log_discrete(axes))
    states = np.prod(shape)
    clamped_q = jax.nn.one_hot(flat, states)
    pos_weights = spatial.initial_coefficients(np.asarray(counts), basis, seed, "gp-log-rate")
    dir_weights = jnp.zeros((basis_heading.shape[1], counts.shape[1]), dtype=jnp.float32)
    m_pos, init_pos = make_adam_runner(poisson_block_objective, .03, maxiter=position_steps, tol=0)
    m_dir, init_dir = make_adam_runner(poisson_block_objective, .03, maxiter=heading_steps, tol=0)
    opt_pos, opt_dir = init_pos(pos_weights), init_dir(dir_weights)

    def stats(q):
        spikes = q.T @ counts
        # Occupancy for each pair of observed heading group and latent grid cell.
        occupancy = jax.ops.segment_sum(q, groups, num_segments=len(design.basis))
        return spikes, occupancy

    stats = jax.jit(stats)
    clamped_stats = stats(clamped_q)
    y_factorial = jax.scipy.special.gammaln(counts + 1).sum()
    jax.block_until_ready((clamped_stats, y_factorial))
    setup_seconds = time.perf_counter() - started

    posterior = clamped_q
    results = {}
    evidence_history, seconds_history = [], []
    for step in range(1, iterations + 1):
        step_started = time.perf_counter()
        spike_by_position, occupancy = clamped_stats if step <= clamp_steps else stats(posterior)
        added_log_rate = basis_heading @ dir_weights
        position_fit = m_pos(pos_weights, opt_pos, basis, spike_by_position,
                             occupancy.T @ jnp.exp(added_log_rate))
        pos_weights, opt_pos = position_fit["params"], position_fit["opt_state"]
        log_spatial = basis @ pos_weights

        if basis_heading.shape[1]:
            heading_fit = m_dir(dir_weights, opt_dir, basis_heading, counts_by_heading,
                                occupancy @ jnp.exp(log_spatial))
            dir_weights, opt_dir = heading_fit["params"], heading_fit["opt_state"]
            added_log_rate = basis_heading @ dir_weights

        if step >= clamp_steps:
            posterior, evidence = decode_emissions(
                counts, log_spatial, added_log_rate, groups, starts, transition, shape)
            evidence += (counts_by_heading * added_log_rate).sum() - y_factorial
            score = float(evidence)
            if not np.isfinite(score):
                raise FloatingPointError(f"Nonfinite log likelihood after update {step}")
        else:
            # During the clamp the position stays fixed at the tracked grid cell.
            score = float((spike_by_position * log_spatial).sum() +
                          (counts_by_heading * added_log_rate).sum() -
                          (jnp.exp(log_spatial) * (occupancy.T @ jnp.exp(added_log_rate))).sum() - y_factorial)
        elapsed = time.perf_counter() - step_started
        evidence_history.append(score)
        seconds_history.append(elapsed)
        if step in save_steps or step == iterations:
            results[step] = (np.asarray(posterior), np.asarray(pos_weights), np.asarray(dir_weights))
        if progress:
            progress(step, score, elapsed)
    return results, np.asarray(evidence_history), np.asarray(seconds_history), setup_seconds
