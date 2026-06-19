"""
credit_and_cva.py
------------------
Translates a counterparty's credit view (internal/external rating) into a
PD term structure and LGD assumption, then combines it with the simulated
exposure profile to compute a (unilateral, no-wrong-way-risk) CVA charge.

CVA formula used (standard discretized expected-exposure approach):

    CVA  =  LGD * sum_i [ EE(t_i) * PD(t_{i-1}, t_i) * DF(t_i) ]

where PD(t_{i-1}, t_i) is the marginal default probability in bucket i,
derived from a hazard-rate (intensity) model calibrated to the counterparty's
rating-implied annual default probability.

This is the same conceptual building block used in xVA desk CVA engines
(Gregory, "The xVA Challenge") — simplified here to a single-name,
single-trade, no-WWR case for a portfolio-piece prototype.
"""

import numpy as np

# Illustrative annual PD term structure by S&P-equivalent rating bucket.
# These are commonly cited indicative levels (broadly consistent with public
# S&P/Moody's average cumulative default studies) -- NOT live agency data.
# In a production setting these would be sourced from the rating agency's
# current published transition/default study or the bank's internal
# PD model output.
RATING_ANNUAL_PD = {
    "AAA": 0.0002,
    "AA":  0.0005,
    "A":   0.0008,
    "BBB": 0.0020,
    "BB":  0.0090,
    "B":   0.0350,
    "CCC": 0.1500,
}

DEFAULT_LGD_SENIOR_UNSECURED = 0.60  # standard 60% LGD assumption (40% recovery)


def hazard_rate_from_annual_pd(annual_pd: float) -> float:
    """Converts an annual default probability to a constant hazard rate
    (intensity) lambda, assuming PD = 1 - exp(-lambda * t)."""
    return -np.log(1 - annual_pd)


def marginal_default_probabilities(eval_times: np.ndarray, hazard_rate: float):
    """
    Survival probability S(t) = exp(-lambda * t).
    Marginal PD in bucket i = S(t_{i-1}) - S(t_i).
    """
    survival = np.exp(-hazard_rate * eval_times)
    survival_prev = np.concatenate(([1.0], survival[:-1]))
    marginal_pd = survival_prev - survival
    return marginal_pd, survival


def compute_cva(eval_times, EE, rating: str, risk_free_rate: float,
                 lgd: float = DEFAULT_LGD_SENIOR_UNSECURED):
    """
    Computes CVA given an exposure profile (eval_times, EE) and a
    counterparty rating bucket.

    Returns a dict with CVA, the marginal PD term structure, survival curve,
    and per-bucket CVA contribution (useful for a "where does the CVA come
    from" chart -- the kind of breakdown a CVA desk reviews).
    """
    annual_pd = RATING_ANNUAL_PD[rating]
    hazard = hazard_rate_from_annual_pd(annual_pd)
    marginal_pd, survival = marginal_default_probabilities(eval_times, hazard)

    discount_factors = np.exp(-risk_free_rate * eval_times)

    cva_contributions = lgd * EE * marginal_pd * discount_factors
    total_cva = cva_contributions.sum()

    return {
        "rating": rating,
        "annual_pd": annual_pd,
        "hazard_rate": hazard,
        "marginal_pd": marginal_pd,
        "survival": survival,
        "discount_factors": discount_factors,
        "cva_contributions": cva_contributions,
        "total_cva": total_cva,
        "lgd": lgd,
    }


def credit_view_from_fundamentals(net_debt_to_ebitda: float, ebitda_to_interest: float):
    """
    A lightweight, transparent rating-bucket heuristic based on two classic
    credit-analysis ratios (leverage and interest coverage) -- mirroring the
    kind of fundamental overlay used in an internal credit rating exercise
    (the same logic family as a corporate credit note on leverage/coverage).

    This is intentionally simple (a real internal ratings-based model uses many
    more factors -- size, industry risk, liquidity, management quality, etc.)
    but it makes the link from fundamentals -> rating bucket -> PD explicit
    and defensible in an interview setting.
    """
    if net_debt_to_ebitda < 1.5 and ebitda_to_interest > 10:
        return "AA"
    elif net_debt_to_ebitda < 2.5 and ebitda_to_interest > 6:
        return "A"
    elif net_debt_to_ebitda < 3.5 and ebitda_to_interest > 4:
        return "BBB"
    elif net_debt_to_ebitda < 4.5 and ebitda_to_interest > 2.5:
        return "BB"
    elif net_debt_to_ebitda < 6.0 and ebitda_to_interest > 1.5:
        return "B"
    else:
        return "CCC"
