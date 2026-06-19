"""
run_analysis.py
-----------------
End-to-end CCR + CVA analysis for two illustrative counterparties:
  1. A high-grade name (e.g. an A-rated industrial)
  2. A leveraged / high-yield name (e.g. a BB-rated industrial, consistent
     with the Tata Steel-style internal credit rating exercise leverage profile)

Trade: 5-year USD fixed-for-floating interest rate swap, $50mm notional,
bank pays fixed.

Run: python3 run_analysis.py
"""

import sys
sys.path.insert(0, "/home/claude/ccr-cva-project/src")

import numpy as np
from rate_model import HullWhiteSimulator
from swap_exposure import compute_exposure_profile, apply_csa_collateral
from credit_and_cva import compute_cva, credit_view_from_fundamentals

# ---------------------------------------------------------------
# Trade & market assumptions
# ---------------------------------------------------------------
NOTIONAL = 50_000_000
FIXED_RATE = 0.045          # 4.5% fixed leg, set near current USD swap levels
R0 = 0.045                  # current short rate
MATURITY_YEARS = 5
N_PATHS = 20_000
N_STEPS = 260                # ~weekly steps over 5 years
PFE_QUANTILE = 0.95

print("=" * 70)
print("COUNTERPARTY CREDIT RISK (CCR) + CVA ANALYSIS")
print(f"Trade: 5Y USD Fixed-for-Floating IRS | Notional ${NOTIONAL:,.0f} | Bank pays fixed @ {FIXED_RATE:.2%}")
print("=" * 70)

# ---------------------------------------------------------------
# Step 1: Simulate rate paths (shared market scenario set across both
# counterparties -- exposure depends on the trade/market, not the name)
# ---------------------------------------------------------------
sim = HullWhiteSimulator(r0=R0, a=0.03, sigma=0.012, seed=42)
time_grid, rate_paths = sim.simulate_paths(N_PATHS, N_STEPS, MATURITY_YEARS)
print(f"\n[1] Simulated {N_PATHS:,} short-rate paths over {MATURITY_YEARS}Y horizon.")
print(f"    Terminal rate distribution: mean={rate_paths[:,-1].mean():.3%}, std={rate_paths[:,-1].std():.3%}")

# ---------------------------------------------------------------
# Step 2: Exposure profile (PFE / EE / EPE) - counterparty-agnostic
# ---------------------------------------------------------------
exposure = compute_exposure_profile(
    rate_paths, time_grid, FIXED_RATE, NOTIONAL, MATURITY_YEARS,
    freq_per_year=4, pfe_quantile=PFE_QUANTILE, eval_points=20
)
print(f"\n[2] Exposure profile computed.")
print(f"    EPE (Expected Positive Exposure): ${exposure['EPE']:,.0f}")
print(f"    Peak PFE ({PFE_QUANTILE:.0%}ile): ${exposure['PFE'].max():,.0f} "
      f"at t={exposure['eval_times'][np.argmax(exposure['PFE'])]:.2f}y")

# CSA overlay example: $2mm threshold
CSA_THRESHOLD = 2_000_000
collateralized_exposure = apply_csa_collateral(exposure["positive_exposure"], CSA_THRESHOLD)
ee_with_csa = collateralized_exposure.mean(axis=1)
print(f"\n[2b] With ${CSA_THRESHOLD:,.0f} CSA threshold:")
print(f"    EPE drops from ${exposure['EPE']:,.0f} to ${ee_with_csa.mean():,.0f} "
      f"({(1 - ee_with_csa.mean()/exposure['EPE']):.1%} reduction)")

# ---------------------------------------------------------------
# Step 3: Credit view on two counterparties (fundamentals -> rating -> PD)
# ---------------------------------------------------------------
print("\n" + "=" * 70)
print("COUNTERPARTY CREDIT VIEWS")
print("=" * 70)

counterparties = {
    "Counterparty A (high-grade industrial)": {
        "net_debt_to_ebitda": 1.8,
        "ebitda_to_interest": 9.5,
    },
    "Counterparty B (leveraged industrial, Tata Steel-style profile)": {
        "net_debt_to_ebitda": 3.9,
        "ebitda_to_interest": 3.2,
    },
}

results = {}
for name, fundamentals in counterparties.items():
    rating = credit_view_from_fundamentals(**fundamentals)
    cva_result = compute_cva(
        exposure["eval_times"], exposure["EE"], rating,
        risk_free_rate=R0, lgd=0.60
    )
    results[name] = cva_result

    print(f"\n{name}")
    print(f"  Net Debt/EBITDA: {fundamentals['net_debt_to_ebitda']:.1f}x | "
          f"EBITDA/Interest: {fundamentals['ebitda_to_interest']:.1f}x")
    print(f"  --> Implied rating bucket: {rating}  (annual PD: {cva_result['annual_pd']:.2%})")
    print(f"  --> 5Y cumulative default probability: {1 - cva_result['survival'][-1]:.2%}")
    print(f"  --> CVA charge: ${cva_result['total_cva']:,.0f} "
          f"({cva_result['total_cva']/NOTIONAL*10000:.1f} bps of notional)")

print("\n" + "=" * 70)
print(f"CVA differential (B vs A): "
      f"${results[list(counterparties.keys())[1]]['total_cva'] - results[list(counterparties.keys())[0]]['total_cva']:,.0f}")
print("This is the same exposure profile, repriced purely on credit quality --")
print("isolating the marginal cost of counterparty risk for the lower-rated name.")
print("=" * 70)

# Save key outputs for plotting
import pickle
with open("/home/claude/ccr-cva-project/output/results.pkl", "wb") as f:
    pickle.dump({
        "exposure": exposure,
        "ee_with_csa": ee_with_csa,
        "csa_threshold": CSA_THRESHOLD,
        "results": results,
        "rate_paths": rate_paths[:200],  # sample for plotting
        "time_grid": time_grid,
    }, f)
print("\nResults saved to output/results.pkl")
