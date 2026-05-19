# SOLUTION.md

## Reproducibility instructions

1. Clone the repository or create a folder with the following files:
   - `applicant_solution.py` (the solution script)
   - `task_and_baseline.py` (unchanged, as provided)
   - `challenge.mat` (the dataset) – will be downloaded automatically by the script

2. Install required packages (Python 3.8+):
   ```bash
   pip install numpy scipy gdown
   
3. Run the solution:
    ```bash
    python applicant_solution.py
This downloads the dataset (if not present), computes the baseline and the applicant’s scores, and writes results.json.

The final metric is results.json["yours"]["average_db"]. It should be approximately 7.0 dB (small numerical variations up to ±0.1 dB are acceptable due to BLAS/environment differences).

No modification of task_and_baseline.py or the dataset file is required.

## Final solution description
### What was modified
Inside applicant_solution.py, the placeholder your_canceller was replaced with a two‑stage interference canceller:

#### Stage 1: TX‑driven nonlinear prediction – uses the provided fit_tx_prediction from the baseline.

#### Stage 2: External spatially coherent interference removal via a rank‑1 spatial filter.

#### Approach
1. Remove the TX‑predictable part
The baseline’s fit_tx_prediction(rx) estimates the interference that can be expressed as a nonlinear function of the transmitted signals. This model uses 10 cross‑product terms and 13 temporal lags. All signals are pre‑filtered with the scoring band‑pass filter so that the model focuses on the frequency region where the interference is strongest.

2. Estimate the external interference E
After subtracting the TX‑driven part, the residual contains the external interference (which is spatially coherent across the four receive channels) plus noise.

3. Final cleaned signal
    ```text 
    rx_hat = rx - tx_pred - E_band.
The subtracted interference consists of a TX‑nonlinear component and a spatially coherent rank‑1 component, fulfilling the explainability requirements.

### Why this approach?
1. The problem explicitly models the interference as I = F_c(TX) + E, where E is spatially coherent across the four receive channels. The baseline only removes F_c(TX). Adding the rank‑1 removal of E directly addresses the missing part.

2. The rank‑1 method is simple, fast, and provably satisfies the explainability check (the removed energy decomposes into a TX‑driven part and a rank‑1 part).

3. No extra domain knowledge or complex feature engineering was required; the building blocks were already present in the provided helpers.

### What contributed most to improving the metric
The addition of the external interference removal (E_band) after the TX prediction lifted the average cancellation from ~4 dB (baseline) to ~7 dB. This single step gave the largest gain.

### Experiments and failed attempts
1. Expanded nonlinear basis (failed). I tried adding extra polynomial terms to the TX model:
tx_i * |tx_i|² (AM/AM distortion) for each of the 6 channels and tx_i * |tx_j|² (cross‑modulation) for all pairs i≠j.

This increased the number of basis functions from 10 to 46, and with the original 13 lags the feature count grew from 130 to 598. Even with increased regularisation (up to 1e‑3) and combined with the rank‑1 E removal, the average cancellation dropped to ~3.9 dB – worse than the baseline alone.
Reason for failure: The new features introduced strong multicollinearity and overfitting. They captured noise rather than the true TX‑dependent interference, degrading the TX prediction and, consequently, the rank‑1 estimation.

2. Iterative refinement (failed)
A two‑pass scheme was tested:

Pass 1: tx_pred1 = fit_tx(rx) → residual → E1 → cleaned rx2 = rx - E1.

Pass 2: re‑train TX model on rx2 → tx_pred2 → residual → E2 → final rx_hat = rx - tx_pred2 - E2.

This yielded worse results (~3.9 dB) compared to the single‑pass approach.
Reason for failure: With the already imperfect TX model, the iterative feedback amplified estimation errors, making the separation between TX‑driven and external components unstable.

3. Weighted rank‑1 PCA

A weighted version of the rank‑1 filter was implemented, where channels with lower residual power were given higher weight in the covariance estimation (to compensate for uneven noise levels). This slightly improved the average from ~7.0 dB to ~7.08 dB, but the gain was marginal and the benefit did not justify the extra complexity for the final submission. We opted for the standard (unweighted) rank‑1 filter for simplicity and robustness.

## Summary of final choice
The simplest extension of the baseline – adding only the external rank‑1 removal (using the standard, unweighted algorithm) – gave a robust, reproducible improvement to ~7 dB. All attempts to significantly enlarge the feature set or to iterate the estimation introduced instability and degraded performance. Therefore, the final solution keeps the original baseline TX model and appends the standard spatial rank‑1 filter.