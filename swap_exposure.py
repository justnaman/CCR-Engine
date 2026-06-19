"""
swap_exposure.py
-----------------
Values a vanilla fixed-for-floating interest rate swap along each simulated
short-rate path, and aggregates the resulting mark-to-market distribution
into the standard CCR exposure metrics:

  EE  (Expected Exposure)        = average of max(MTM, 0) across paths, per time bucket
  EPE (Expected Positive Exposure) = time-averaged EE over the exposure horizon
  PFE (Potential Future Exposure)  = a high percentile (typically 95th/97.5th) of
                                      the positive-exposure distribution per time bucket

These are the metrics a CVA desk uses to price counterparty credit risk and
that a netting/collateral (CSA) overlay is applied to.
"""

import numpy as np


def discount_factor(rate_path_segment, dt):
    """Discrete discounting along a simulated rate path using trapezoidal
    integration of the short rate (standard short-rate-model bond pricing)."""
    cum_rate = np.cumsum(rate_path_segment) * dt
    return np.exp(-cum_rate)


def price_remaining_swap(rate_paths, time_grid, valuation_idx, maturity_idx,
                          fixed_rate, notional, pay_fixed=True, freq_per_year=4):
    """
    Approximate mark-to-market of a vanilla IRS at a given valuation time index,
    using the simulated short rate as a proxy for the floating leg forward curve
    (a standard simplification for an exposure-engine prototype; a production
    engine would project a full forward curve from the simulated short rate
    rather than using it as a flat proxy).

    Returns MTM value (from the perspective of the counterparty paying fixed
    if pay_fixed=True) for every path at valuation_idx.
    """
    dt_grid = time_grid[1] - time_grid[0]
    n_paths = rate_paths.shape[0]

    remaining_steps = maturity_idx - valuation_idx
    if remaining_steps <= 0:
        return np.zeros(n_paths)

    payment_stride = max(int(round((1 / freq_per_year) / dt_grid)), 1)
    payment_indices = np.arange(valuation_idx + payment_stride, maturity_idx + 1, payment_stride)

    mtm = np.zeros(n_paths)
    for p in range(n_paths):
        r_val = rate_paths[p, valuation_idx]
        df_running = 1.0
        floating_leg_pv = 0.0
        fixed_leg_pv = 0.0
        prev_idx = valuation_idx
        for pay_idx in payment_indices:
            local_rate = rate_paths[p, prev_idx:pay_idx].mean()
            period_yrs = (pay_idx - prev_idx) * dt_grid
            df_running *= np.exp(-local_rate * period_yrs)

            floating_leg_pv += df_running * local_rate * period_yrs * notional
            fixed_leg_pv += df_running * fixed_rate * period_yrs * notional
            prev_idx = pay_idx

        mtm[p] = (floating_leg_pv - fixed_leg_pv) if pay_fixed else (fixed_leg_pv - floating_leg_pv)

    return mtm


def compute_exposure_profile(rate_paths, time_grid, fixed_rate, notional,
                              maturity_years, freq_per_year=4, pfe_quantile=0.95,
                              eval_points=20):
    """
    Computes the full exposure profile (EE, PFE) across a set of evaluation
    time points spanning the swap's life, plus the time-averaged EPE.

    Returns a dict with eval_times, EE, PFE, EPE, and the raw MTM distribution
    matrix (eval_points x n_paths) for further analysis (e.g. CVA integration).
    """
    dt_grid = time_grid[1] - time_grid[0]
    maturity_idx = int(round(maturity_years / dt_grid))

    eval_idxs = np.linspace(1, maturity_idx - 1, eval_points).astype(int)
    eval_times = time_grid[eval_idxs]

    n_paths = rate_paths.shape[0]
    mtm_matrix = np.zeros((eval_points, n_paths))

    for i, val_idx in enumerate(eval_idxs):
        mtm_matrix[i, :] = price_remaining_swap(
            rate_paths, time_grid, val_idx, maturity_idx,
            fixed_rate, notional, pay_fixed=True, freq_per_year=freq_per_year
        )

    positive_exposure = np.maximum(mtm_matrix, 0)

    EE = positive_exposure.mean(axis=1)
    PFE = np.quantile(positive_exposure, pfe_quantile, axis=1)
    EPE = EE.mean()

    return {
        "eval_times": eval_times,
        "EE": EE,
        "PFE": PFE,
        "EPE": EPE,
        "mtm_matrix": mtm_matrix,
        "positive_exposure": positive_exposure,
    }


def apply_csa_collateral(positive_exposure, threshold):
    """
    Applies a simple unilateral CSA (Credit Support Annex) threshold overlay:
    exposure above the threshold is assumed collateralized and excluded from
    counterparty risk; exposure is floored at the threshold.

    This demonstrates the netting/collateral mechanic that converts gross
    exposure into the residual exposure actually relevant for CVA.
    """
    return np.minimum(positive_exposure, threshold)
