"""Tests for low-level stimulus-to-covariate preparation in the NCRF stack."""

# Author: Proloy Das <email:proloyd94@gmail.com>
# License: BSD (3-clause)
import numpy as np

from ncrf._data import covariate_from_stim
from ncrf._linalg import gaussian_basis, woodbury_rank_update_inv
from ncrf._solver import ExtendedSolver
from .fetch import load

from eelbrain import Categorial, concatenate


def test_gaussian_basis():
    basis = gaussian_basis(5, np.linspace(0, 1, 11), 0.1)
    shifted_basis = gaussian_basis(5, np.linspace(10, 11, 11), 0.1)

    assert basis.shape == (11, 4)
    np.testing.assert_allclose(basis, shifted_basis)


def test_woodbury_rank_update_inv():
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((8, 8))
    sigma = matrix @ matrix.T + np.eye(8)
    lead_block = rng.standard_normal((8, 2))
    delta = np.array([[0.2, 0.03], [0.03, -0.1]])
    updated_sigma = sigma + lead_block @ delta @ lead_block.T

    actual = woodbury_rank_update_inv(np.linalg.inv(sigma), lead_block, delta)
    expected = np.linalg.inv(updated_sigma)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)

    # A singular rank update cannot use the small-matrix inverse, so verify
    # that the direct-recomputation fallback returns the same result.
    singular_delta = np.array([[0.2, 0.0], [0.0, 0.0]])
    updated_sigma = sigma + lead_block @ singular_delta @ lead_block.T
    actual = woodbury_rank_update_inv(np.linalg.inv(sigma), lead_block, singular_delta)
    expected = np.linalg.inv(updated_sigma)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)


def test_fast_gamma_solver_fixed_orientation():
    class Forward:
        space = None
        source = range(2)
        whitened_lead_field = np.array([
            [0.4, 0.1],
            [0.2, 0.5],
            [0.3, 0.2],
        ])
        whitened_noise_covariance = np.eye(3) * 0.1

        @staticmethod
        def source_block(index):
            return slice(index, index + 1)

    forward = Forward()
    solver = ExtendedSolver(forward, n_iter=1, n_iterc=2, n_iterf=1)
    initial_gamma = [np.array([[0.4]]), np.array([[0.3]])]
    initial_sigma = np.eye(3)
    solver._init_gamma = [initial_gamma]
    solver._init_sigma_b = [initial_sigma]
    solver.Gamma = [None]
    solver.Sigma_b = [None]

    meg = np.array([
        [0.1, 0.3, 0.2, 0.5],
        [0.4, 0.2, 0.6, 0.1],
        [0.2, 0.5, 0.3, 0.4],
    ])
    covariates = np.ones((4, 1))
    solver._solve_fast_ml([(meg, covariates)], np.zeros((2, 1)))

    assert np.isfinite(solver.Gamma[0]).all()
    assert np.isfinite(solver.Sigma_b[0]).all()
    expected_sigma = initial_sigma.copy()
    for index, (gamma_new, gamma_old) in enumerate(zip(solver.Gamma[0], initial_gamma)):
        lead_block = forward.whitened_lead_field[:, index:index + 1]
        expected_sigma += lead_block @ (gamma_new - gamma_old) @ lead_block.T
    np.testing.assert_allclose(solver.Sigma_b[0], expected_sigma)

    # Singular initial covariance must fall back to the standard solver.
    solver._init_sigma_b = [np.diag([1.0, 1.0, 0.0])]
    solver.Gamma = [None]
    solver.Sigma_b = [None]
    solver._solve_fast_ml([(meg, covariates)], np.zeros((2, 1)))
    assert np.isfinite(solver.Gamma[0]).all()
    assert np.isfinite(solver.Sigma_b[0]).all()


def test_covariate_from_stim():
    stim = load('stim')[0]
    # Test if difference between list of stimuli and concatenated stimuli
    diff = stim.diff('time')

    start = [-20, -20]
    stop = [20, 20]
    filter_lengths = np.subtract(stop, start) + 1
    covariates = covariate_from_stim([stim, diff], filter_lengths, start)

    conc = concatenate([stim, diff.clip(0)], Categorial('rep', ['on', 'off']))
    covariates_conc = covariate_from_stim(conc, filter_lengths, start)

    assert np.array(covariates).shape == np.array(covariates_conc).shape
    np.testing.assert_allclose(np.array(covariates)[0, 0, 0], np.array(covariates_conc)[0, 0, 0], rtol=0.001)

    # Test if shifted covariate array is equal to unshifted
    start = [-20]
    stop = [20]
    filter_lengths = np.subtract(stop, start) + 1
    covariates = covariate_from_stim([stim], filter_lengths, start)

    start = [0]
    stop = [40]
    filter_lengths = np.subtract(stop, start) + 1
    covariates_shift = covariate_from_stim([stim], filter_lengths, start)

    assert covariates[0].shape[0] == len(stim.get_dim('time'))
    np.testing.assert_array_equal(covariates[0][:-20], covariates_shift[0][20:])
