import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import numpy as np


def plot_svm_accuracy(X, y, cv, c_vals=(0.1, 0.5, 0.7, 1.0, 2.0, 5.0, 10), gammas=(0.001, 0.01, 0.05, 0.1), seed=30):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for g in gammas:
        accs = [
            cross_val_score(
                make_pipeline(StandardScaler(), SVC(C=c, kernel="rbf", gamma=g, random_state=seed)),
                X, y, cv=cv, scoring="accuracy",
            ).mean()
            for c in c_vals
        ]
        ax.plot([str(c) for c in c_vals], accs, marker="o", label=f"gamma={g}")

    ax.set(title="RBF SVM 5-Fold CV Accuracy", xlabel="C", ylabel="Mean CV Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


# Plot mean channel firing rates, 2D PCA projections, and PCA variance explained
def plot_data_overview(X_valid, y_valid, Z, evr):
    rest_means = X_valid[y_valid == 0].mean(axis=0)
    press_means = X_valid[y_valid == 1].mean(axis=0)
    pcs = np.arange(1, len(evr) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax1, ax2, ax3 = axes.ravel()

    # Mean spike count per channel (Rest vs Press)
    ch = np.arange(1, 17)
    ax1.bar(ch - 0.18, rest_means, width=0.36, label="Rest (0)")
    ax1.bar(ch + 0.18, press_means, width=0.36, label="Press (1)")
    ax1.set_title("Mean Spike Count per Channel")
    ax1.set_xlabel("Channel")
    ax1.set_ylabel("Mean Spikes / Bin")
    ax1.set_xticks(ch)
    ax1.legend()

    # 2D PCA scatter (PC1 vs PC2)
    ax2.scatter(Z[y_valid == 0, 0], Z[y_valid == 0, 1], s=12, alpha=0.5, label="Rest (0)")
    ax2.scatter(Z[y_valid == 1, 0], Z[y_valid == 1, 1], s=12, alpha=0.5, label="Press (1)")
    ax2.set_title("PCA (Single-Bin)")
    ax2.set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)")
    ax2.set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    ax2.legend()

    # Explained variance ratio per principal component
    ax3.plot(pcs, evr * 100, marker="o")
    ax3.set_title("Explained Variance Ratio by PC")
    ax3.set_xlabel("Principal Component")
    ax3.set_ylabel("Variance Explained (%)")
    ax3.set_xticks(pcs)
    ax3.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
