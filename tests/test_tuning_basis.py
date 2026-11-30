"""Check the tuning covariance independently of the SVD eigenvector signs."""

import numpy as np
import pytest

from poor_man_gplvm.core import PoissonGPLVMJump1D, generate_basis
from poor_man_gplvm.core_2d import PoissonGPLVMJump2D, generate_basis_nd


def test_custom_kernel_retains_requested_eigenvalues():
    kernel = np.diag([16., 4., 1.])
    basis = generate_basis(None, 3, 0.9, include_bias=False, custom_kernel=kernel)
    np.testing.assert_allclose(basis @ basis.T, np.diag([16., 4., 0.]), atol=1e-5)


def test_grid_basis_reproduces_rbf_covariance():
    grid = (2, 3)
    basis = generate_basis_nd(1., grid, explained_variance_threshold_basis=1.)
    kernels = [np.exp(-np.subtract.outer(np.arange(n), np.arange(n)) ** 2) for n in grid]
    np.testing.assert_array_equal(basis[:, 0], np.ones(np.prod(grid)))
    np.testing.assert_allclose(basis[:, 1:] @ basis[:, 1:].T, np.kron(*kernels), atol=1e-5)


@pytest.mark.parametrize("model_type, grid", [
    (PoissonGPLVMJump1D, {"n_latent_bin": 4}),
    (PoissonGPLVMJump2D, {"n_latent_bin_per_dim": (2, 2)}),
])
@pytest.mark.parametrize("classic", [False, True])
def test_restore_missing_basis_uses_saved_scaling(model_type, grid, classic):
    eigenvalues = np.array([16., 9., 4., 1.])
    model = model_type(n_neuron=2, custom_tuning_kernel=np.diag(eigenvalues), **grid)
    state = model.__getstate__()
    del state["tuning_basis"]
    if classic:
        del state["legacy_fourth_root"]
    restored = model_type.__new__(model_type)
    restored.__setstate__(state)
    basis = restored.tuning_basis[:, 1:]
    expected = np.sqrt(eigenvalues) if classic else eigenvalues
    np.testing.assert_allclose(basis @ basis.T, np.diag(expected), atol=1e-5)
