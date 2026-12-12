import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step_0 import load_neural_data

# Add history on the left for the first bins and captures a history
def get_history(spike_matrix, hist_len, pad_mode="edge"):
    n_channels, n_bins = spike_matrix.shape

    # Add columns on the left so first bins have a full window
    padded = np.pad(spike_matrix, ((0, 0), (hist_len, 0)), mode=pad_mode)

    # Output: rows - bins,  collumns - initial and history for yeach channel
    n_cols = n_channels * (hist_len + 1)
    output = np.empty((n_bins, n_cols), dtype=float)

    # Slide a window (hist_len + 1) across every time bin t
    for t in range(n_bins):
        window = padded[:, t : t + hist_len + 1]  # shape: (16, hist_len + 1)
        output[t] = window.ravel()                # 1D row of length 16 * (hist_len + 1)

    return output


# Build history features across all bins and keep only valid (0 or 1) labels
def get_prepared_data(train_spike, train_state, hist_len, pad_mode="edge"):
    valid_mask = ~np.isnan(train_state)
    x_all = get_history(train_spike, hist_len=hist_len, pad_mode=pad_mode)
    return x_all[valid_mask], train_state[valid_mask].astype(int)


if __name__ == "__main__":

    # By training Logistic Regression modell, select best history lenght
    train_spike, train_state, _ = load_neural_data("data_set.mat")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=30)

    print(f"{'Hist (H)':>8} | {'Window':>8} | {'Features':>8} | {'5-Fold CV Acc':>14}")
    print("-" * 50)

    for h in range(11):
        X_valid, y_valid = get_prepared_data(train_spike, train_state, hist_len=h)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
        scores = cross_val_score(model, X_valid, y_valid, cv=cv, scoring="accuracy")
        print(f"{h:8d} | {(h + 1) * 100:5d} ms | {X_valid.shape[1]:8d} | {scores.mean():13.2%}")
