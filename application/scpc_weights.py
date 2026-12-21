# -*- coding: utf-8 -*-
"""Low-frequency spatial weights for SCPC-type inference (Mueller and Watson, 2022, Econometrica 90(6);
2023, Journal of Econometrics 233(1)), written for this paper.

Only the weights are needed here: the moment variance is (n/q) R R' with R the q low-frequency weight vectors, and the
critical values come from the F distribution (Supplement, Section on the SCPC variance). The number of weights q is
chosen as in Mueller and Watson: the smallest expected confidence-interval length among q = 1..q_max, with the critical
value of each q set so that the test of a scalar mean controls size over a family of exponential covariance functions
exp(-c d), c between the benchmark c0 (average pairwise correlation rho_bar) and the value giving correlation 1e-5.

Interface used by the application scripts:  w = SCPCWeights(D);  w.q  (int);  w.r  (n x q array).
D is the matrix of pairwise distances, scaled to [0, 1]."""
import numpy as np
from scipy import stats
from scipy.special import gammaln

# Gauss-Legendre nodes on (0, 1) for the integral representation of the rejection probability
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(40)
_U = 0.5 * (_NODES + 1.0)
_WU = 0.5 * _WEIGHTS


def _mean_offdiag_corr(c, dist_lower):
    return float(np.mean(np.exp(-c * dist_lower)))


def calibrate_decay(rho_bar, D, tol=1e-3):
    """Decay c such that the average pairwise correlation exp(-c d) over distinct pairs equals rho_bar.
    Bracket by halving/doubling from 10, then bisect on the log scale until the bracket is narrower than tol."""
    dist_lower = D[np.tril_indices(D.shape[0], -1)]
    lo = hi = 10.0
    while _mean_offdiag_corr(lo, dist_lower) <= rho_bar:
        hi, lo = lo, lo / 2.0
    while _mean_offdiag_corr(hi, dist_lower) >= rho_bar and hi <= 1e4:
        lo, hi = hi, hi * 2.0
    while hi - lo > tol:
        mid = np.sqrt(lo * hi)
        if _mean_offdiag_corr(mid, dist_lower) < rho_bar:
            hi = mid
        else:
            lo = mid
    return float(np.sqrt(lo * hi))


def rejection_prob(k, omegas):
    """P(|t| > k sqrt(q)) for the SCPC t statistic under each covariance in omegas (array m x (q+1) x (q+1),
    first row/column: the mean direction, the rest: the q weights). k is on the scale cv / sqrt(q).
    Uses the eigenvalues of diag(1, -k^2 I) Omega and the Imhof-type integral evaluated by Gauss-Legendre."""
    M = np.array(omegas, dtype=float, copy=True)
    M[:, 1:, :] *= -k * k
    ev = np.sort(np.linalg.eigvals(M).real, axis=1)[:, ::-1]
    ratio = -ev[:, 1:] / ev[:, :1]                              # m x q, nonnegative
    one_minus_u2 = 1.0 - _U ** 2                                # nodes
    terms = 1.0 + ratio[:, None, :] / one_minus_u2[None, :, None]
    integrand = 1.0 / np.sqrt(one_minus_u2[None, :] * np.prod(terms, axis=2))
    return (2.0 / np.pi) * (integrand @ _WU)


def critical_value(omegas, alpha, q):
    """Smallest critical value (t scale) that controls size alpha over all covariances in omegas.
    Start from the least favourable covariance found so far, solve for its critical value by bisection,
    and move to a covariance that still over-rejects until none does."""
    om = omegas[:, :q + 1, :q + 1]
    worst = 0
    step = 1.0 / np.sqrt(q)
    while True:
        lo = hi = stats.t.ppf(1.0 - alpha / 2.0, q) / np.sqrt(q)
        while rejection_prob(hi, om[worst:worst + 1])[0] > alpha:
            lo, hi = hi, hi + step
        mid = 0.5 * (lo + hi)
        while hi - lo > 1e-3 * step:
            mid = 0.5 * (lo + hi)
            if rejection_prob(mid, om[worst:worst + 1])[0] > alpha:
                lo = mid
            else:
                hi = mid
        probs = rejection_prob(mid, om)
        j = int(np.argmax(probs))
        if j == worst or probs[j] <= alpha + 1e-4:
            return mid * np.sqrt(q)
        worst = j


class SCPCWeights:
    """Low-frequency weights and the chosen q for a set of locations with scaled distance matrix D."""

    def __init__(self, D, rho_bar=0.03, alpha=0.05, q_max=20, grid_ratio=1.2):
        D = np.asarray(D, dtype=float)
        n = D.shape[0]
        c0 = calibrate_decay(rho_bar, D)
        c_min_corr = calibrate_decay(1e-5, D)
        n_grid = max(2, int(np.ceil(np.log(c_min_corr / c0) / np.log(grid_ratio))))

        # eigenvectors of the doubly demeaned benchmark covariance, largest eigenvalues first
        sigma0 = np.exp(-c0 * D)
        sigma0 = sigma0 - sigma0.mean(axis=0)
        sigma0 = sigma0 - sigma0.mean(axis=1, keepdims=True)
        _, vecs = np.linalg.eigh(0.5 * (sigma0 + sigma0.T))
        low_freq = vecs[:, ::-1][:, :q_max]
        basis = np.column_stack([np.full(n, 1.0 / np.sqrt(n)), low_freq])

        # size is controlled over exp(-c d) for c = c0 * grid_ratio^i, i = 0..n_grid-1
        omegas = np.array([basis.T @ np.exp(-c0 * grid_ratio ** i * D) @ basis for i in range(n_grid)])
        qs = np.arange(1, q_max + 1)
        cvs = np.array([critical_value(omegas, alpha, int(q)) for q in qs])
        # expected length of the interval is proportional to cv * E[sqrt(chi2_q / q)]
        exp_len = cvs / np.sqrt(qs) * np.exp(gammaln((qs + 1) / 2.0) - gammaln(qs / 2.0))
        self.q = int(qs[np.argmin(exp_len)])
        self.cv = float(cvs[self.q - 1])
        self.r = basis[:, 1:self.q + 1]
        self.c0 = c0
