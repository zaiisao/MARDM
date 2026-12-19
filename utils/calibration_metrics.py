"""Historical virtual-observation and clean residual calibration metrics."""
import math
import numpy as np

def eval_expected_nll_and_calib(r_arr, rhat_arr, m_pred, cov_pred, s_mat, dim, eps_draws):
    """Analytic expected NLL of U = R + eps and separate U vs clean-R calibration."""
    r = r_arr.reshape(-1, dim)
    rh = rhat_arr.reshape(-1, dim)
    diff = r - m_pred(rh)

    sign, logdet = np.linalg.slogdet(cov_pred)
    if sign <= 0:
        raise ValueError("Non-PD covariance")
    inv_cov = np.linalg.inv(cov_pred)

    quad_r = np.sum((diff @ inv_cov) * diff, axis=1)
    tr_s = float(np.trace(inv_cov @ s_mat))
    nll_u = 0.5 * (dim * math.log(2.0 * math.pi) + logdet + quad_r + tr_s)
    ms_mahal_u = (quad_r + tr_s) / dim

    chi2_95 = 3.841458820694124 if dim == 1 else 5.991464547107979
    # Virtual-observation 95% coverage using 16 deterministic Gaussian noise draws per obs
    # eps_draws has shape [N, 16, dim]
    u_diff = diff[:, None, :] + eps_draws
    quad_u = np.einsum("nkd,de,nke->nk", u_diff, inv_cov, u_diff)
    cov95_u = (quad_u <= chi2_95).mean(axis=1)

    # Clean-residual coverage & standardized error using cov_clean = cov_pred - s_mat
    cov_clean = cov_pred - s_mat
    if float(np.linalg.eigvalsh(cov_clean).min()) > 1e-12:
        inv_clean = np.linalg.inv(cov_clean)
        quad_clean = np.sum((diff @ inv_clean) * diff, axis=1)
        ms_mahal_clean = quad_clean / dim
        cov95_clean = (quad_clean <= chi2_95).astype(np.float64)
    else:
        ms_mahal_clean = np.full(len(r), np.nan)
        cov95_clean = np.full(len(r), np.nan)

    return {
        "nll_u_per_dof": nll_u / dim,
        "mean_sq_mahalanobis_u_per_dof": ms_mahal_u,
        "cov95_u": cov95_u,
        "mean_sq_mahalanobis_clean_per_dof": ms_mahal_clean,
        "cov95_clean": cov95_clean,
        "abs_bias": np.linalg.norm(diff, axis=1),
        "signed_diff_mean": diff.mean(axis=0),
    }


