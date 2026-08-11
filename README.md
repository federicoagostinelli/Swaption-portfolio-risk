# Interest Rate Portfolio Risk & Delta-Hedging

## Overview
This repository contains a quantitative case study on interest rate risk management and delta-hedging. The project focuses on assessing the exposure of an interest rate derivatives portfolio (comprising a long payer swaption and a vanilla receiver Interest Rate Swap) and implementing strategies to immunize it against both parallel shifts and non-parallel yield curve dynamics.

## Key Features & Methodology
The core of the analysis relies on building a robust pricing framework and extracting advanced risk metrics to evaluate different hedging allocations:

* **Yield Curve Bootstrapping:** Construction of the mid-rate discount curve using deposits, futures, and market swap rates.
* **Derivatives Valuation:** 
  * Pricing of ATM Payer Swaptions using the Black formula.
  * Mark-to-Market (MtM) valuation of Vanilla IRS via standard net cash flow discounting.
* **Risk Metrics Calculation:**
  * **Parallel DV01:** Exact numerical evaluation of the portfolio's sensitivity to a 1 basis point parallel shift.
  * **Analytical Approximation:** Estimation of DV01 using the swaption Delta ($\Delta$) and the Macaulay Duration of an equivalent interbank fixed par coupon bond.
  * **Coarse-Grained Bucket DV01:** Isolation of shape risks by defining macro-buckets at key tenors (10-year and 15-year nodes) to capture non-parallel sensitivities.
* **Delta-Hedging Strategies:**
  * **Single-Instrument Hedge:** Neutralizing the parallel DV01 using a single 10-year IRS.
  * **Multi-Instrument Hedge (Curve Shape Hedging):** Solving a linear system to allocate notionals across 10-year and 15-year liquid swaps, successfully immunizing the portfolio against localized pillar risks.
* **Scenario Analysis:** Simulation of a curve flattening scenario (+1 bp on the 10y node, -1 bp on the 15y node) to evaluate and compare the P&L of the different hedging strategies.

## Tech Stack
* **Python** (Main programming language)
* **QuantLib** (Quantitative finance library for pricing and instrument modeling)
* **NumPy / SciPy** (Linear algebra, interpolation, and numerical optimization)
* **Pandas** (Data manipulation and time-series handling)
* **Matplotlib / Plotly** (Visualization of curve shocks and bucket functions)

## Results Summary
The quantitative analysis demonstrates the structural limitations of relying solely on analytical approximations and parallel shifts for risk management. 

Under a simulated **curve flattening scenario**, the single-instrument hedge (based only on parallel DV01) resulted in a significant loss due to its inability to capture shape changes. Conversely, the multi-instrument hedging strategy, structured around Coarse-Grained Bucket DV01s, successfully neutralized the exposure at multiple points along the curve, reducing the residual P&L to negligible levels and confirming its robustness against non-parallel market shocks.

## Structure of the Repository
* `contracts/`: Object-oriented wrappers for financial instruments (`InterestRateSwap.py`, `Swaption.py`).
* `utilities/`: Core functions for yield curve bootstrapping, market data loading, and shock simulations.
* `main_analysis.ipynb`: The primary Jupyter Notebook containing the end-to-end execution of the pricing, risk assessment, and hedging scenario analysis.
