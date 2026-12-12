from pathlib import Path

import numpy as np
import scipy.io as sio
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Imprt preprocesing functions from previous steps
from step_0 import load_neural_data
from step_1 import get_history, get_prepared_data

# Data preprocessing, model initialization, training, prediction and output reshaping
def get_decoded_data(train_spike, train_state, test_spike, hist_len=5, c_val=1.0, gamma=0.01, pad_mode="edge", random_state=30):
    X_train, y_train = get_prepared_data(train_spike, train_state, hist_len, pad_mode)
    X_test = get_history(test_spike, hist_len, pad_mode)

    model = make_pipeline(StandardScaler(), SVC(C=c_val, kernel="rbf", gamma=gamma, random_state=random_state))
    model.fit(X_train, y_train)
    raw_preds = model.predict(X_test).astype(int)
    return raw_preds.reshape(1, -1)


if __name__ == "__main__":
    train_spike, train_state, test_spike = load_neural_data("data_set.mat") # Load the dataset
    decoded_state = get_decoded_data(train_spike, train_state, test_spike)  # Decode the dataset

    # Explore result
    print("decoded_state shape:", decoded_state.shape)
    print("Unique values:", np.unique(decoded_state))
    print(f"Rest (0): {(decoded_state == 0).sum()} | "f"Press (1): {(decoded_state == 1).sum()}")

    # Save result in decoded_state.mat
    out_path = Path("decoded_state.mat")
    sio.savemat(out_path, {"decodedState": decoded_state})
    print(f"Saved {out_path}")

