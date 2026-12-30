"""Small dual-space Euclidean projection for frozen gradient diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def project_halfspaces(rows, proposal, fixed_dot=None, tolerance=1e-8, maxiter=20000):
    """Project a selected parameter displacement under linear constraints.

    `rows` contains only projected coordinates. `fixed_dot[i]` is the
    contribution g_i dot d_outside from coordinates held at their proposal.
    The constraint is therefore rows[i] dot u + fixed_dot[i] <= 0.

    Returns the projected coordinates, dual variables, and KKT diagnostics.
    Rows are normalized internally; positive scaling leaves each half-space
    unchanged. All solver arithmetic is float64.
    """
    g = np.asarray(rows, dtype=np.float64)
    d0 = np.asarray(proposal, dtype=np.float64).reshape(-1)
    if g.ndim != 2 or g.shape[1] != d0.size:
        raise ValueError(f"rows {g.shape} and proposal {d0.shape} disagree")
    outside = np.zeros(g.shape[0], dtype=np.float64) if fixed_dot is None else np.asarray(fixed_dot, dtype=np.float64)
    if outside.shape != (g.shape[0],):
        raise ValueError("fixed_dot must have one entry per constraint")
    norms = np.linalg.norm(g, axis=1)
    zero = norms <= np.finfo(np.float64).tiny
    if np.any(zero & (outside > tolerance)):
        return d0.copy(), np.zeros(g.shape[0]), {
            "success": False, "status": "zero-gradient constraint violated by fixed coordinates",
            "max_violation": float(np.maximum(outside, 0).max()), "zero_gradient_count": int(zero.sum()),
        }
    keep = ~zero
    if not np.any(keep):
        violation = outside
        return d0.copy(), np.zeros(g.shape[0]), {
            "success": bool(np.max(violation, initial=-np.inf) <= tolerance), "status": "all rows zero",
            "max_violation": float(np.maximum(violation, 0).max(initial=0)), "zero_gradient_count": int(zero.sum()),
        }

    # Normalize constraint rows, including the fixed-coordinate right-hand side.
    # If the caller already normalized in place, reuse the matrix to avoid a
    # second parameter-by-constraint allocation.
    pre_normalized = bool(not np.any(zero) and np.max(np.abs(norms - 1.0), initial=0.0) <= 1e-10)
    if pre_normalized:
        gn = g
        rhs = outside
    else:
        gn = g[keep] / norms[keep, None]
        rhs = outside[keep] / norms[keep]
    gram = gn @ gn.T
    b = gn @ d0 + rhs
    gram = (gram + gram.T) * 0.5

    def objective(lam):
        return 0.5 * float(lam @ gram @ lam) - float(lam @ b)

    def jac(lam):
        return gram @ lam - b

    result = minimize(objective, np.zeros(len(b), dtype=np.float64), jac=jac,
                      method="L-BFGS-B", bounds=[(0.0, None)] * len(b),
                      options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": int(maxiter), "maxls": 50})
    lam_kept = np.maximum(np.asarray(result.x, dtype=np.float64), 0.0)
    projected = d0 - gn.T @ lam_kept
    primal = gn @ projected + rhs
    grad_dual = gram @ lam_kept - b
    dual_violation = max(0.0, -float(lam_kept.min(initial=0.0)))
    active = lam_kept > tolerance
    comp = float(np.max(np.abs(lam_kept * primal), initial=0.0))
    max_violation = float(np.maximum(primal, 0.0).max(initial=0.0))
    stationarity = float(np.linalg.norm(projected - d0 + gn.T @ lam_kept))
    ok = bool(result.success and max_violation <= tolerance and dual_violation <= tolerance
              and comp <= max(1e-7, 10 * tolerance) and stationarity <= max(1e-8, tolerance))
    dual = np.zeros(g.shape[0], dtype=np.float64)
    dual[keep] = lam_kept / norms[keep]
    return projected, dual, {
        "success": ok, "status": str(result.message), "iterations": int(result.nit),
        "max_violation": max_violation, "dual_violation": dual_violation,
        "complementarity": comp, "stationarity_residual": stationarity,
        "active_constraints": int(active.sum()), "zero_gradient_count": int(zero.sum()),
        "projection_distance": float(np.linalg.norm(projected - d0)),
        "projected_norm": float(np.linalg.norm(projected)),
        "proposal_norm": float(np.linalg.norm(d0)),
        "dual_objective": float(objective(lam_kept)),
    }
