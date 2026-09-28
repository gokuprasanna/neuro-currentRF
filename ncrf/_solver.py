"""Iterative optimization for a single NCRF fit.

:class:`Solver` runs the alternating FASTA/Champagne procedure that estimates
the TRF coefficients and per-trial source/data covariances, while
:class:`FitHistory` records the requested per-iteration quantities.
"""
from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from math import log10, sqrt
from multiprocessing import current_process

import numpy as np
from scipy import linalg
from tqdm import tqdm

from ._fastac import Fasta
from ._data import RegressionData
from ._forward import ForwardModel
from ._initialization import mne_initialization
from ._linalg import _inv_sqrtm, compute_gamma
from ._penalties import g, g_group, proxg_group_opt, shrink
from ._typing import _R_tol, FloatArray, GradientFunction, ObjectiveFunction


@dataclass
class FitHistory:
    """Per-iteration quantities accumulated during fitting.

    Each ``store_*`` flag selects whether the matching quantity is retained.
    :meth:`record` appends to a list only when its flag is set, so the amount of
    stored history can range from nothing to the full optimization trajectory.

    Attributes
    ----------
    objective
        Objective value after each outer iteration.
    residual
        Relative change in ``theta`` after each outer iteration (the convergence
        criterion).
    theta, gamma, sigma_b
        Trajectories of the corresponding solver quantities; populated only when
        the matching ``store_*`` flag is set.
    """
    store_objective: bool = True
    store_residual: bool = True
    store_theta: bool = False
    store_gamma: bool = False
    store_sigma_b: bool = False
    objective: list[float] = field(default_factory=list)
    residual: list[float] = field(default_factory=list)
    theta: list[FloatArray] = field(default_factory=list)
    gamma: list = field(default_factory=list)
    sigma_b: list = field(default_factory=list)

    def record(
            self,
            *,
            objective: float = None,
            residual: float = None,
            theta: FloatArray = None,
            gamma: object = None,
            sigma_b: object = None,
    ) -> None:
        """Append the supplied quantities for which storage is enabled."""
        if self.store_objective and objective is not None:
            self.objective.append(objective)
        if self.store_residual and residual is not None:
            self.residual.append(residual)
        if self.store_theta and theta is not None:
            self.theta.append(theta.copy())
        if self.store_gamma and gamma is not None:
            self.gamma.append(copy.deepcopy(gamma))
        if self.store_sigma_b and sigma_b is not None:
            self.sigma_b.append(copy.deepcopy(sigma_b))


def _evaluate_objective(
        forward: ForwardModel,
        theta: FloatArray,
        Sigma_b: list,
        data: RegressionData,
        return_wl2: bool = False,
) -> float | tuple[float, float]:
    """Negative-log-likelihood objective for whitened ``data`` given the weights.

    Shared by the optimizer (:meth:`Solver.run`, for its history) and the fitted
    model (:meth:`NCRFModel.eval_obj`); depends only on ``forward``/``theta``/
    ``Sigma_b``. ``data`` must already be whitened.
    """
    ll2 = 0
    logdet = 0
    for key, (meg, covariate) in enumerate(data):
        y = meg - np.dot(np.dot(forward.whitened_lead_field, theta), covariate.T)
        Cb = np.dot(y, y.T)  # empirical data covariance
        try:
            yhat = linalg.cholesky(Cb, lower=True)
        except np.linalg.LinAlgError:
            hi = y.shape[0] - 1
            lo = max(y.shape[0] - y.shape[1], 0)
            e, v = linalg.eigh(Cb, subset_by_index=(lo, hi))
            tol = e[-1] * _R_tol
            indices = e > tol
            yhat = v[:, indices] * np.sqrt(e[indices])

        sigma_b = Sigma_b[key]
        try:
            Lc = linalg.cholesky(sigma_b, lower=True)
            y = linalg.solve(Lc, yhat)
            logdet_ = np.log(np.diag(Lc)).sum()
        except np.linalg.LinAlgError:
            Lc, e = _inv_sqrtm(sigma_b, return_eig=True)
            y = np.dot(Lc, yhat)
            logdet_ = -np.log(e).sum()

        ll2 += 0.5 * (y ** 2).sum()
        logdet += logdet_
    if return_wl2:
        return (ll2 + logdet) / len(data), ll2 / len(data)
    return (ll2 + logdet) / len(data)


class Solver:
    """Transient state and iterative optimization for a single fit.

    A solver is bound to a read-only :class:`ForwardModel`.  It can be run on
    different datasets (e.g. cross-validation folds) without interfering with other
    solvers built from the same forward model.  After :meth:`run`, the estimate is
    available in ``theta``, ``Gamma`` and ``Sigma_b``.

    Parameters
    ----------
    forward
        Shared, read-only forward model.
    n_iter
        Number of outer iterations.
    n_iterc
        Number of Champagne iterations per outer iteration.
    n_iterf
        Number of FASTA iterations per outer iteration.

    Attributes
    ----------
    forward, n_iter, n_iterc, n_iterf
        Configuration, fixed for the lifetime of the solver (see Parameters).
    mu
        Regularization parameter; ``None`` until set by :meth:`run`. Read by
        :meth:`NCRFResult._from_fit`. Not used by :meth:`gradient`.
    theta
        TRF coefficients over the Gabor basis; the main estimate. ``None`` until
        :meth:`run` (or :meth:`gradient`) initializes it. Read by
        :meth:`NCRFResult._from_fit`.
    Gamma
        Per-trial source covariance estimates. ``None`` until initialized; read
        by :meth:`NCRFResult._from_fit`.
    Sigma_b
        Per-trial data covariance estimates. ``None`` until initialized; read by
        :meth:`NCRFResult._from_fit`.
    _init_gamma, _init_sigma_b
        Per-trial initialization seeds (initial source variances and data
        covariances) computed once in :meth:`_initialize`; ``theta``,
        ``Gamma`` and ``Sigma_b`` are seeded from these.
    """

    def __init__(
            self,
            forward: ForwardModel,
            n_iter: int,
            n_iterc: int,
            n_iterf: int,
    ) -> None:
        # configuration (immutable)
        self.forward = forward
        self.n_iter = n_iter
        self.n_iterc = n_iterc
        self.n_iterf = n_iterf
        # regularization (set by run())
        self.mu: float | None = None
        # initialization seeds (set by _initialize)
        self._init_gamma: list | None = None
        self._init_sigma_b: list[FloatArray] | None = None
        # working estimate (set during run())
        self.theta: FloatArray | None = None
        self.Gamma: list | None = None
        self.Sigma_b: list[FloatArray] | None = None

    def _initialize(self, data: RegressionData) -> None:
        """Seed solver state from a minimum-norm style initialization.

        Called once per solver, from the alternative entry points :meth:`run` and
        :meth:`gradient` (each used on its own solver instance, so this never runs
        twice on the same solver). Computes the MNE seeds ``_init_gamma`` /
        ``_init_sigma_b`` — which :meth:`_solve` re-reads at the start of every
        Champagne solve — and seeds the working estimate ``theta`` / ``Gamma`` /
        ``Sigma_b``.
        """
        # MNE-based seeds (re-read by _solve on every Champagne solve)
        self._init_gamma = []
        self._init_sigma_b = []
        for y, _ in data:
            t = y.shape[1]
            gamma, data_cov = mne_initialization(y * (t ** 0.5), self.forward.whitened_lead_field)
            gamma = np.reshape(gamma, (-1, self.forward.dc))
            self._init_gamma.append([np.diag(g) for g in gamma])
            self._init_sigma_b.append(self.forward.whitened_noise_covariance + data_cov)
        # working estimate, seeded from the above
        self.Gamma = [copy.deepcopy(g) for g in self._init_gamma]
        self.Sigma_b = [s.copy() for s in self._init_sigma_b]
        l = sum(basis.shape[1] * (len(dim) if dim else 1) for basis, dim in zip(data.basis, data.stim_dims))
        self.theta = np.zeros((self.forward.lead_field.shape[1], l), dtype=np.float64)

    def _solve(
            self,
            data: RegressionData,
            theta: FloatArray,
            n_iterc: int | None = None,
    ) -> None:
        """Champagne steps implementation

        Parameters
        ----------
        data
            Whitened regression data to fit.
        theta
            Coefficients of the TRFs over the Gabor basis.

        Notes
        -----
        Implementation details can be found at:
        D. P. Wipf, J. P. Owen, H. T. Attias, K. Sekihara, and S. S. Nagarajan,
        “Robust Bayesian estimation of the location, orientation, and time course
        of multiple correlated neural sources using MEG,” NeuroImage, vol. 49,
        no. 1, pp. 641–655, 2010
        """
        logger = logging.getLogger('Champagne')
        # Choose dc
        if self.forward.space:
            dc = len(self.forward.space)
        else:
            dc = 1

        if n_iterc is None:
            n_iterc = self.n_iterc

        logger.debug('Champagne Iterations start:')
        logger.debug('trial \t time taken')
        for key, (meg, covariates) in enumerate(data):
            start = time.time()
            y = meg - np.dot(np.dot(self.forward.whitened_lead_field, theta), covariates.T)
            Cb = np.dot(y, y.T)  # empirical data covariance

            hi = y.shape[0] - 1
            lo = max(y.shape[0] - y.shape[1], 0)
            e, v = linalg.eigh(Cb, subset_by_index=(lo, hi))
            tol = e[-1] * _R_tol
            indices = e > tol
            yhat = v[:, indices] * np.sqrt(e[indices])[None, :]

            gamma = copy.deepcopy(self._init_gamma[key])
            sigma_b = self._init_sigma_b[key].copy()

            # champagne iterations
            for it in range(n_iterc):
                # pre-compute some useful matrices
                try:
                    Lc = linalg.cholesky(sigma_b, lower=True)
                    lhat = linalg.solve(Lc, self.forward.whitened_lead_field)
                    ytilde = linalg.solve(Lc, yhat)
                except np.linalg.LinAlgError:
                    Lc = _inv_sqrtm(sigma_b)
                    lhat = np.dot(Lc, self.forward.whitened_lead_field)
                    ytilde = np.dot(Lc, yhat)

                # compute sigma_b for the next iteration
                sigma_b[:] = self.forward.whitened_noise_covariance[:]

                for i in range(len(self.forward.source)):
                    block = self.forward.source_block(i)
                    if dc > 1:
                        # update Xi
                        x = np.dot(gamma[i], np.dot(lhat[:, block].T, ytilde))
                        # update Zi
                        z = np.dot(lhat[:, block].T, lhat[:, block])
                    else:
                        # update Xi
                        x = gamma[i] * lhat[:, i].T.dot(ytilde)
                        # update Zi
                        z = (lhat[:, i] ** 2).sum()

                    # update Ti
                    gamma[i] = compute_gamma(z, x, dc)

                    # update sigma_b for next iteration
                    lead_block = self.forward.whitened_lead_field[:, block]
                    sigma_b += np.dot(lead_block, np.dot(gamma[i], lead_block.T))

            self.Gamma[key] = gamma
            self.Sigma_b[key] = sigma_b
            end = time.time()
            logger.debug(f'{key} \t {end - start}')

    def run(
            self,
            data: RegressionData,
            mu: float,
            tol: float,
            history: FitHistory,
            verbose: bool = False,
    ) -> None:
        """Run the alternating FASTA/Champagne optimization for regularization ``mu``.

        Leaves ``theta``, ``Gamma`` and ``Sigma_b`` populated and records the
        requested per-iteration quantities into ``history``.
        """
        logger = logging.getLogger(__name__)
        self.mu = mu
        self._initialize(data)

        if self.forward.space:
            def g_funct(x): return g_group(x, self.mu)
            def prox_g(x, t): return proxg_group_opt(x, self.mu * t)
        else:
            def g_funct(x): return g(x, self.mu)
            def prox_g(x, t): return shrink(x, self.mu * t)

        theta = self.theta
        myname = current_process().name

        if verbose:
            iter_o = tqdm(range(self.n_iter))
        else:
            iter_o = range(self.n_iter)

        logger.debug('process:iteration \t objective value \t %% change')
        for i in iter_o:
            funct, grad_funct = self._construct_f(data)
            logger.debug(f"Before FASTA:{funct(self.theta)}")
            Theta = Fasta(funct, g_funct, grad_funct, prox_g, n_iter=self.n_iterf)
            Theta.learn(theta)

            residual = self._residual(theta, Theta.coefs_)
            history.record(residual=residual)
            theta = Theta.coefs_
            self.theta = theta
            logger.debug(f"After FASTA: {funct(self.theta)}")

            if residual < tol:
                break

            self._solve(data, theta)
            objective = _evaluate_objective(self.forward, self.theta, self.Sigma_b, data)
            history.record(objective=objective, theta=self.theta, gamma=self.Gamma, sigma_b=self.Sigma_b)
            logger.debug(f'{myname}:{i} \t {objective} \t {residual * 100}')

    def _construct_f(self, data: RegressionData) -> tuple[ObjectiveFunction, GradientFunction]:
        """Build the smooth objective and gradient passed to FASTA.

        Parameters
        ----------
        data
            Prepared regression data.
        """
        leadfields = []
        bEs = []
        bbts = []
        for i in range(len(data)):
            Linv = _inv_sqrtm(self.Sigma_b[i])
            leadfields.append(np.dot(Linv, self.forward.whitened_lead_field))
            bEs.append(np.dot(Linv, data.bE[i]))
            bbts.append(np.trace(np.dot(Linv, np.dot(Linv, data.bbt[i]).T)))

        def f(L, x, bbt, bE, EtE):
            Lx = np.dot(L, x)
            y = bbt - 2 * np.sum(bE * Lx) + np.sum(Lx * np.dot(Lx, EtE))
            return 0.5 * y

        def gradf(L, x, bE, EtE):
            y = bE - np.dot(np.dot(L, x), EtE)
            return -np.dot(L.T, y)

        def funct(x):
            fval = 0.0
            for i in range(len(data)):
                fval = fval + f(leadfields[i], x, bbts[i], bEs[i], data.EtE[i])
            return fval

        def grad_funct(x):
            grad = gradf(leadfields[0], x, bEs[0], data.EtE[0]).astype(np.float64)
            for i in range(1, len(data)):
                grad += gradf(leadfields[i], x, bEs[i], data.EtE[i])
            return grad

        return funct, grad_funct

    def gradient(self, data: RegressionData) -> FloatArray:
        """Per-source gradient magnitude of the data-fit term at the zero estimate.

        Runs an unregularized warm covariance solve and returns the magnitude of
        the smooth objective's gradient at ``theta = 0``, used to calibrate the
        regularization grid (see :func:`find_mu_range`). Independent of ``mu``.
        """
        self._initialize(data)
        self._solve(data, self.theta, n_iterc=30)
        _, grad_funct = self._construct_f(data)
        x = grad_funct(self.theta)
        if self.forward.space:
            x = x.reshape(-1, self.forward.dc, x.shape[1])
            return np.linalg.norm(x, axis=1)
        return np.abs(x)

    @staticmethod
    def _residual(theta0: FloatArray, theta1: FloatArray) -> float:
        diff = theta1 - theta0
        num = diff ** 2
        den = theta0 ** 2
        if den.sum() <= 0:
            return np.inf
        else:
            return sqrt(num.sum() / den.sum())


def find_mu_range(gradient: FloatArray, p: float = 99.0) -> FloatArray:
    """Regularization grid spanning two decades up to the gradient's p-th percentile."""
    hi = log10(np.percentile(gradient, p))
    return np.logspace(hi - 2, hi, 7)


# =============================================================================
# NEW: additive extension -- alternative solvers, as a subclass. Nothing
# above this line was modified. Inherits __init__, _initialize, _construct_f,
# gradient, _residual from Solver UNCHANGED. Each new optimization method
# this project tries becomes one new method here, alongside _solve_fast_ml --
# not a change to Solver itself.
# =============================================================================
 
from ._linalg import woodbury_rank_update_inv  # new import, additive
 
 
class ExtendedSolver(Solver):
    """Drop-in extension of :class:`Solver` for trying alternative
    optimization methods. Every method already on :class:`Solver` works
    identically here (inherited, not reimplemented); this class only ADDS
    new methods, one per alternative technique, so :class:`Solver` itself
    never needs to change as new methods are tried.
 
    Currently adds:
    - :meth:`_solve_fast_ml` / :meth:`run_fast_gamma` -- Woodbury-accelerated
      Champagne update (see project discussion for the derivation and
      numeric validation).
 
    To add another optimization method later: add one more method here
    (e.g. `_solve_mackay` / `run_mackay_gamma`), following the same shape --
    never touch :class:`Solver` or the methods already added here.
    """
 
    def _solve_fast_ml(
            self,
            data: RegressionData,
            theta: FloatArray,
            n_iterc: int | None = None,
    ) -> None:
        """Faster alternative to :meth:`Solver._solve` (same Champagne
        algorithm, same :func:`compute_gamma` update rule, called
        identically and unmodified -- only *how* ``sigma_b`` and its
        inverse are maintained across the per-source sweep changes).
 
        :meth:`Solver._solve` rebuilds ``sigma_b`` from scratch and
        refactorizes it (a fresh Cholesky solved against the *entire* lead
        field) at the start of every one of the ``n_iterc`` Champagne
        sub-iterations, even though only one source's ``gamma[i]`` changes
        at a time within the per-source loop. This method instead
        maintains ``sigma_b`` and ``sigma_b_inv`` incrementally: after each
        source's ``gamma[i]`` update, both are refreshed with a cheap
        rank-``dc`` (Woodbury) update instead of a full O(N^3)
        recomputation -- exact, not an approximation (verified numerically
        against direct recomputation; see project discussion). Also more
        "sequential" (Gauss-Seidel-style) than :meth:`Solver._solve`'s
        batch (Jacobi-style) sweep: each source's update immediately
        benefits from the most current information about every other
        source's covariance contribution.
 
        Same inputs/outputs as :meth:`Solver._solve`: leaves
        ``self.Gamma[key]`` / ``self.Sigma_b[key]`` populated; the two
        methods should converge to the same fixed point, though per-
        iteration trajectories can differ slightly due to the sequential
        vs. batch update order.
        """
        logger = logging.getLogger('Champagne-fast')
        if self.forward.space:
            dc = len(self.forward.space)
        else:
            dc = 1
 
        if n_iterc is None:
            n_iterc = self.n_iterc
 
        logger.debug('Fast (Woodbury) Champagne iterations start:')
        logger.debug('trial \t time taken')
        for key, (meg, covariates) in enumerate(data):
            start = time.time()
            y = meg - np.dot(np.dot(self.forward.whitened_lead_field, theta), covariates.T)
            Cb = np.dot(y, y.T)  # empirical data covariance
 
            hi = y.shape[0] - 1
            lo = max(y.shape[0] - y.shape[1], 0)
            e, v = linalg.eigh(Cb, subset_by_index=(lo, hi))
            tol = e[-1] * _R_tol
            indices = e > tol
            yhat = v[:, indices] * np.sqrt(e[indices])[None, :]
 
            gamma = copy.deepcopy(self._init_gamma[key])
            if dc == 1:
                # compute_gamma() returns a scalar for fixed orientation;
                # use scalar blocks during updates to avoid singleton axes.
                gamma = [np.asarray(g).item() for g in gamma]
            sigma_b = self._init_sigma_b[key].copy()
            try:
                sigma_b_factor = linalg.cho_factor(sigma_b, lower=True)
            except linalg.LinAlgError:
                # The regular solver supports singular covariances via an
                # inverse-square-root fallback; preserve that behavior here.
                super()._solve(data, theta, n_iterc)
                return
            sigma_b_inv = linalg.cho_solve(sigma_b_factor, np.eye(sigma_b.shape[0]))
 
            for it in range(n_iterc):
                for i in range(len(self.forward.source)):
                    block = self.forward.source_block(i)
                    lead_block = self.forward.whitened_lead_field[:, block]
 
                    if dc > 1:
                        # Xi, Zi computed directly from sigma_b_inv --
                        # exactly equivalent to _solve's Cholesky-based
                        # lhat/ytilde form (verified numerically; see
                        # project discussion), just without needing a
                        # fresh Cholesky of the whole matrix each time.
                        x = np.dot(gamma[i], np.dot(lead_block.T, np.dot(sigma_b_inv, yhat)))
                        z = np.dot(lead_block.T, np.dot(sigma_b_inv, lead_block))
                    else:
                        x = gamma[i] * np.dot(lead_block.T, np.dot(sigma_b_inv, yhat)).ravel()
                        z = np.dot(lead_block.T, np.dot(sigma_b_inv, lead_block)).item()
 
                    gamma_old = gamma[i]
                    gamma[i] = compute_gamma(z, x, dc)  # SAME, unmodified update rule
 
                    if dc > 1:
                        delta = gamma[i] - gamma_old
                        changed = np.abs(delta).max() > 1e-14
                    else:
                        delta_value = gamma[i] - gamma_old
                        changed = abs(delta_value) > 1e-14
 
                    if not changed:
                        continue
 
                    if dc > 1:
                        sigma_b += lead_block @ delta @ lead_block.T
                        sigma_b_inv = woodbury_rank_update_inv(sigma_b_inv, lead_block, delta)
                    else:
                        sigma_b += delta_value * (lead_block @ lead_block.T)
                        delta = np.array([[delta_value]])
                        sigma_b_inv = woodbury_rank_update_inv(sigma_b_inv, lead_block, delta)
 
            self.Gamma[key] = [np.array([[g]]) for g in gamma] if dc == 1 else gamma
            self.Sigma_b[key] = sigma_b
            end = time.time()
            logger.debug(f'{key} \t {end - start}')
 
    def run_fast_gamma(
            self,
            data: RegressionData,
            mu: float,
            tol: float,
            history: FitHistory,
            verbose: bool = False,
    ) -> None:
        """Same alternating FASTA/Champagne optimization as :meth:`Solver.run`,
        using :meth:`_solve_fast_ml` (Woodbury-accelerated Gamma update)
        instead of :meth:`Solver._solve` for the covariance-estimation step.
        See :meth:`Solver.run` for parameter documentation.
        """
        logger = logging.getLogger(__name__)
        self.mu = mu
        self._initialize(data)
 
        if self.forward.space:
            def g_funct(x): return g_group(x, self.mu)
            def prox_g(x, t): return proxg_group_opt(x, self.mu * t)
        else:
            def g_funct(x): return g(x, self.mu)
            def prox_g(x, t): return shrink(x, self.mu * t)
 
        theta = self.theta
        myname = current_process().name
 
        if verbose:
            iter_o = tqdm(range(self.n_iter))
        else:
            iter_o = range(self.n_iter)
 
        logger.debug('process:iteration \t objective value \t %% change (fast gamma)')
        for i in iter_o:
            funct, grad_funct = self._construct_f(data)
            logger.debug(f"Before FASTA:{funct(self.theta)}")
            Theta = Fasta(funct, g_funct, grad_funct, prox_g, n_iter=self.n_iterf)
            Theta.learn(theta)
 
            residual = self._residual(theta, Theta.coefs_)
            history.record(residual=residual)
            theta = Theta.coefs_
            self.theta = theta
            logger.debug(f"After FASTA: {funct(self.theta)}")
 
            if residual < tol:
                break
 
            self._solve_fast_ml(data, theta)
            objective = _evaluate_objective(self.forward, self.theta, self.Sigma_b, data)
            history.record(objective=objective, theta=self.theta, gamma=self.Gamma, sigma_b=self.Sigma_b)
            logger.debug(f'{myname}:{i} \t {objective} \t {residual * 100} (fast gamma)')