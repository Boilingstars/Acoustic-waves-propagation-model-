import json
import gdown

import numpy as np
from scipy.io import loadmat

from task_and_baseline import (
    baseline,
    build_task_helpers,
    MODEL_SUBSET,
    MODEL_LAGS,
    shifted_window,
    shift_signal,
)

# Download the dataset
url = "https://drive.google.com/file/d/1BBHVSI4KB-B8OX46eN1Nm4ARCeq6Rui4/view?usp=sharing"
downloaded_file = "challenge.mat"
gdown.download(url, downloaded_file, quiet=False, fuzzy=True)

data = loadmat("challenge.mat", simplify_cells=True)
tx = data["tx"].astype(np.complex128)
rx = data["rx"].astype(np.complex128)
Fs = float(data["Fs"])
N, _ = tx.shape

tx_n = tx / (np.sqrt(np.mean(np.abs(tx) ** 2, axis=0, keepdims=True)) + 1e-30)
helpers = build_task_helpers(tx_n, Fs, N)


def your_canceller(tx_n, rx):
    score_filter = helpers["score_filter"]
    tx_prediction = helpers["fit_tx_prediction"]

    def rank1_from_band_matrix(band_matrix):
        cov = band_matrix.conj().T @ band_matrix / band_matrix.shape[0]
        _, vecs = np.linalg.eigh(cov)
        shared = band_matrix @ vecs[:, -1]
        denom = np.vdot(shared, shared) + 1e-30
        return np.column_stack(
            [
                (np.vdot(shared, band_matrix[:, ch]) / denom) * shared
                for ch in range(band_matrix.shape[1])
            ]
        )

    tx_pred = tx_prediction(rx)
    rx_after_tx = rx - tx_pred

    # Used for deleting constant distortion from coherent source
    resid_band = np.column_stack([score_filter(rx_after_tx[:, ch]) for ch in range(4)])
    E_band = rank1_from_band_matrix(resid_band)

    rx_hat = rx - tx_pred - E_band
    return rx_hat


print("\n=== Baseline ===")
baseline_reds, baseline_avg = helpers["score"](
    rx, baseline(tx_n, rx, helpers["fit_tx_prediction"]), label="baseline"
)

print("=== Your Solution ===")
yours_reds, yours_avg = helpers["score"](
    rx, your_canceller(tx_n, rx), label="yours"
)

results = {
    "baseline": {
        "per_channel_db": baseline_reds,
        "average_db": baseline_avg,
    },
    "yours": {
        "per_channel_db": yours_reds,
        "average_db": yours_avg,
    },
}

with open("results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
