import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from step_0 import load_neural_data
from step_1 import get_prepared_data
from plot import plot_svm_accuracy


# Compare Logistic Regression and RBF SVM across hyperparameters
def tune_and_compare_models(X, y, cv, random_state=30):
    results = []

    # Logistic Regression (tune inverse regularization C)
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=c_val, max_iter=1000, random_state=random_state),
        )
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        results.append(("LogReg", f"C={c_val}", scores.mean(), model))

    # RBF SVM (tune C and gamma)
    for c_val in [0.5, 1.0, 5.0]:
        for gamma in [0.001, 0.01]:
            model = make_pipeline(
                StandardScaler(),
                SVC(C=c_val, kernel="rbf", gamma=gamma, random_state=random_state),
            )
            scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
            results.append(("SVM-RBF", f"C={c_val}, gamma={gamma}", scores.mean(), model))

    results.sort(key=lambda item: item[2], reverse=True)
    return results


if __name__ == "__main__":
    
    # Train and compare different models across hyperparameters
    HIST_LEN = 5
    RANDOM_STATE = 30
    train_spike, train_state, _ = load_neural_data("data_set.mat")
    X_valid, y_valid = get_prepared_data(train_spike, train_state, hist_len=HIST_LEN)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    ranked = tune_and_compare_models(X_valid, y_valid, cv, random_state=RANDOM_STATE)

    # Print Results and select the winner
    print(f"Results for H={HIST_LEN} ({(HIST_LEN + 1) * 100} ms window):\n")
    for name, params, acc, _ in ranked:
        print(f"{name:8s} | {params:24s} | 5-Fold CV Acc: {acc:.2%}")

    best_name, best_params, _, best_model = ranked[0]
    y_cv_pred = cross_val_predict(best_model, X_valid, y_valid, cv=cv)
    print(f"\nBest model: {best_name} ({best_params})")
    print(f"Out-of-fold CV accuracy: {accuracy_score(y_valid, y_cv_pred):.2%}")

    # Calculate and print Cofusion Matrix
    print("Confusion Matrix (rows = true [0=Rest, 1=Press], cols = predicted [0=Rest, 1=Press]):")
    cm = confusion_matrix(y_valid, y_cv_pred)
    print(cm)

    # Optional: plot the model perfomance across configurations
    # plot_svm_accuracy(X_valid, y_valid, cv)
