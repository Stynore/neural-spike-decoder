import numpy as np
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from plot import plot_data_overview

# Training dataset loading
def load_neural_data(mat_path="data_set.mat"):
    mat = sio.loadmat(mat_path)
    train_spike = mat["trainSpike"]
    train_state = mat["trainState"].ravel()
    test_spike = mat["testSpike"]
    return train_spike, train_state, test_spike


if __name__ == "__main__":
    train_spike, train_state, test_spike = load_neural_data("data_set.mat")

    # Check array shapes
    print("\ntrain_spike shape:", train_spike.shape)  # Expected (16, 13145)
    print("train_state shape:", train_state.shape)  # Expected (13145,)
    print("test_spike shape:", test_spike.shape)    # Expected (16, 3656)

    # Count labels: NaN = undefined, 0 = rest, 1 = press
    valid_mask = ~np.isnan(train_state)  # True only where label is known (0 or 1)
    n_nan = np.isnan(train_state).sum()
    n_rest = (train_state[valid_mask] == 0).sum()
    n_press = (train_state[valid_mask] == 1).sum()
    print(f"\nTotal bins: {len(train_state)} (Defined: {valid_mask.sum()} | NaN: {n_nan})")
    print(f"Rest: {n_rest} | Press: {n_press}")

    # Transpose (so rows are bins and columns are features, which is required by sklearn)
    X_valid = train_spike[:, valid_mask].T
    y_valid = train_state[valid_mask].astype(int)

    # Standardize channels first so high-firing channels don't dominate variance by scale
    X_scaled = StandardScaler().fit_transform(X_valid)
    pca_full = PCA().fit(X_scaled)
    evr = pca_full.explained_variance_ratio_
    Z = pca_full.transform(X_scaled)
    print("\nExplained variance ratio (PC1, PC2, PC3):", np.round(evr[:3], 4))

    # Optional: plot the datased inspection results:
    # plot_data_overview(X_valid, y_valid, Z, evr)