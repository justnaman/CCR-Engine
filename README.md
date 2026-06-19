# Counterparty Credit Risk & CVA Engine
### Exposure simulation, credit risk translation, and CVA pricing for an interest rate swap portfolio

**Author:** Naman Ojha | FRM Part 1 | [LinkedIn](https://linkedin.com/in/naman-ojha)

---

## What this is

A from-scratch Python implementation of the core methodology used by a counterparty
credit risk (CCR) / CVA desk to answer one question: **"What does it cost us, in
expected loss terms, to face this counterparty on this trade?"**

The project covers the full chain a CCR analyst works through:

1. **Simulate the market** — generate thousands of future interest rate scenarios
2. **Price exposure under each scenario** — value an interest rate swap along every path to get a distribution of future mark-to-market outcomes
3. **Translate a credit view into a PD** — convert counterparty fundamentals (leverage, coverage ratios) into a rating bucket and default probability term structure
4. **Price the counterparty risk** — combine exposure and credit risk into a CVA charge, and show how collateral (CSA) terms change the answer

This is deliberately built as a **prototype/demonstration engine**, not a production
system — see [Scope & Assumptions](#scope-and-honest-assumptions) below for exactly
where I simplified and why, and what a production implementation would add.

---

## Why I built this

My background is in consumer credit risk strategy (Citi, Axis Bank) — stress testing,
loss forecasting, and portfolio risk management, but for retail unsecured lending, not
wholesale/markets counterparties. I wanted to prove to myself (and demonstrate to
anyone evaluating me for a CCR, CVA, or markets credit risk role) that the underlying
skill — translating uncertainty into a quantified risk number that informs a decision —
transfers, even though the asset class and tooling are different.

The project also deliberately mirrors the two things a CCR/CVA analyst does in their
first six months on a desk: build exposure simulation intuition, and learn to read a
credit view out of a counterparty's financials. I paired this with a separate internal
credit rating exercise (Tata Steel, available on request) to practice the second half
end-to-end.

---

## Results (headline numbers)

**Trade:** 5-year USD fixed-for-floating interest rate swap, $50mm notional, bank pays fixed at 4.50%

| Metric | Value |
|---|---|
| Expected Positive Exposure (EPE), no CSA | $777,910 |
| Peak Potential Future Exposure (PFE, 95th %ile) | $4,731,577 at ~0.5y |
| EPE reduction from $2mm CSA threshold | 27.0% |

| Counterparty | Leverage profile | Implied rating | 5Y cumulative PD | CVA charge | CVA (bps of notional) |
|---|---|---|---|---|---|
| A — high-grade industrial | 1.8x Net Debt/EBITDA, 9.5x coverage | A | 0.40% | $1,660 | 0.3 bps |
| B — leveraged industrial (Tata Steel-style profile) | 3.9x Net Debt/EBITDA, 3.2x coverage | BB | 4.40% | $18,488 | 3.7 bps |

**The takeaway:** holding the trade and the exposure profile constant, moving the
counterparty from A-rated to BB-rated multiplies the CVA charge by ~11x. This isolates
the pure credit-quality cost of facing a riskier counterparty — exactly the kind of
number a CVA desk would quote into a trade's pricing, or a CCR analyst would flag in a
limit/exposure review.

---

## Charts

### 1. Exposure profile
![Exposure Profile](output/01_exposure_profile.png)

The classic "hump and decay" shape for an amortizing-notional-equivalent swap exposure:
exposure rises in the first ~6 months as rate uncertainty accumulates faster than the
notional amortizes via fixed payments, then decays toward zero as the trade approaches
maturity (less time for rates to move, fewer remaining cashflows at risk). The dashed
line shows how a CSA collateral threshold caps exposure, materially reducing both EE
and the resulting CVA.

### 2. CVA — credit quality comparison
![CVA Comparison](output/02_cva_comparison.png)

Same exposure profile, two different counterparties. The entire difference in the bars
is attributable to credit quality (PD), not market risk — this is the decomposition a
CVA desk reviews to explain why one counterparty's trades are priced wider than another's.

### 3. Simulated rate paths
![Rate Paths](output/03_rate_paths.png)

200 of the 20,000 simulated short-rate paths (Hull-White one-factor model), showing the
mean-reverting, fan-out behavior that drives the exposure simulation.

---

## Methodology

### Exposure engine
- **Rate model:** Hull-White one-factor short-rate model, `dr = a(θ−r)dt + σdW`,
  calibrated to illustrative but realistic USD rate-vol parameters (documented in
  `src/rate_model.py`)
- **Monte Carlo:** 20,000 simulated paths, weekly time steps over the 5Y trade life
- **Swap valuation:** the swap is repriced along every path at 20 evaluation points,
  using the simulated short rate as the floating-leg forward proxy
- **Exposure metrics:** EE (Expected Exposure), EPE (time-averaged EE), and PFE
  (95th percentile of positive exposure) computed per the standard discretized
  expected-exposure approach
- **Collateral:** a simple unilateral CSA threshold overlay demonstrating the
  exposure-mitigation mechanic

### Credit engine
- **Rating → PD:** a hazard-rate (intensity) model converts an annual PD into a full
  survival curve and marginal default probability term structure
- **Fundamentals → rating:** a transparent two-ratio heuristic (Net Debt/EBITDA,
  EBITDA/Interest) buckets a counterparty into a rating, in the same spirit as the
  leverage/coverage analysis used in an internal credit rating exercise
- **CVA formula:** `CVA = LGD × Σ [EE(tᵢ) × marginal_PD(tᵢ) × DF(tᵢ)]` — the standard
  discretized unilateral CVA approximation (see Jon Gregory, *The xVA Challenge*)

---

## Scope and honest assumptions

I'd rather be upfront about every simplification than have it surface as a surprise in
an interview. None of these are mistakes — they're conscious scoping decisions for a
~weekend portfolio piece, and I can speak to what each one would take to remove:

| Simplification | What a production engine would do instead |
|---|---|
| Hull-White short rate as a flat proxy for the floating leg | Bootstrap a full forward curve from the simulated short rate (or simulate the full curve via a multi-factor model, e.g. LMM) |
| Single risk factor (rates only) | Multi-factor: rates + FX + credit spreads jointly, with correlation |
| No wrong-way risk | Model WWR by correlating the counterparty's hazard rate to the exposure-driving risk factor |
| Illustrative PD-by-rating table | Sourced from the bank's internal PD model or the rating agency's current default study |
| Unilateral CVA only | Bilateral CVA/DVA, plus FVA/MVA/KVA as part of a full xVA stack |
| Simple CSA threshold | Full CSA mechanics: minimum transfer amount, independent amounts, margin period of risk |
| No live market data feed (sandboxed environment) | Bloomberg/Reuters live curve and vol surface feed |

---

## Repo structure

```
ccr-cva-project/
├── src/
│   ├── rate_model.py        # Hull-White short-rate simulator
│   ├── swap_exposure.py     # IRS valuation, EE/PFE/EPE, CSA overlay
│   ├── credit_and_cva.py    # PD term structure, rating heuristic, CVA calc
│   ├── run_analysis.py      # End-to-end runner
│   └── make_plots.py        # Chart generation
├── output/                  # Generated charts + pickled results
└── README.md
```

## Running it

```bash
pip install numpy pandas scipy matplotlib
cd src
python3 run_analysis.py   # runs the full simulation + CVA calc, prints results
python3 make_plots.py     # generates the charts in output/
```

---

## Related work

This project pairs with a separate **internal credit rating exercise on Tata Steel**
(full leverage/coverage/qualitative writeup, available on request), which this
project's "Counterparty B" fundamentals are styled after — together they cover both
halves of the CCR analyst skill set: quantifying exposure, and forming a credit view.
