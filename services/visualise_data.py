import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def plot_distributions(
    original_df: pd.DataFrame,
    scaled_df: pd.DataFrame,
    numeric_cols: list[str],
) -> None:
    fig1, axes1 = plt.subplots(len(numeric_cols), 1, figsize=(10, 8))
    if len(numeric_cols) == 1:
        axes1 = [axes1]

    for i, col in enumerate(numeric_cols):
        axes1[i].hist(original_df[col], bins=30, color="steelblue", edgecolor="white")
        axes1[i].set_title(f"{col} — Original")
        axes1[i].set_ylabel("Frequency")

    fig1.tight_layout()
    fig1.savefig("plots/distribution_original.png", dpi=150)
    plt.show()
    print("Original distributions saved to plots/distribution_original.png")

    fig2, axes2 = plt.subplots(len(numeric_cols), 1, figsize=(10, 8))
    if len(numeric_cols) == 1:
        axes2 = [axes2]

    for i, col in enumerate(numeric_cols):
        axes2[i].hist(scaled_df[col], bins=30, color="darkorange", edgecolor="white")
        axes2[i].set_title(f"{col} — MinMax")
        axes2[i].set_ylabel("Frequency")

    fig2.tight_layout()
    fig2.savefig("plots/distribution_minmax.png", dpi=150)
    plt.show()
    print("MinMax distributions saved to plots/distribution_minmax.png")


def plot_pca_variance(pca: PCA) -> None:
    cumulative_var = np.cumsum(pca.explained_variance_ratio_)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(
        range(1, len(pca.explained_variance_ratio_) + 1),
        pca.explained_variance_ratio_,
        color="steelblue",
        label="Individual",
    )
    ax.step(
        range(1, len(cumulative_var) + 1),
        cumulative_var,
        where="mid",
        color="darkorange",
        linewidth=2,
        label="Cumulative",
    )
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("PCA — Cumulative Explained Variance")
    ax.set_xticks(range(1, len(cumulative_var) + 1))
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/pca_cumulative_variance.png", dpi=150)
    plt.show()
    print("PCA plot saved to plots/pca_cumulative_variance.png")


def plot_mlp_loss_curves(
    results: list[dict],
    hidden_layer_configs: list[tuple],
) -> None:
    fig, axes = plt.subplots(1, len(hidden_layer_configs), figsize=(18, 5), sharey=True)

    for idx, hidden in enumerate(hidden_layer_configs):
        ax = axes[idx]
        for r in results:
            if r["hidden_layers"] == str(hidden):
                ax.plot(r["loss_curve"], label=r["activation"])
        ax.set_title(f"Hidden layers: {hidden}")
        ax.set_xlabel("Iteration")
        if idx == 0:
            ax.set_ylabel("Training Loss")
        ax.legend()

    fig.suptitle("MLP Training Loss Curves", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig("plots/mlp_loss_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("Loss curves saved to plots/mlp_loss_curves.png")


def plot_mlp_accuracy(results: list[dict]) -> None:
    labels = [f"{r['hidden_layers']}\n{r['activation']}" for r in results]
    train_accs = [r["train_acc"] for r in results]
    test_accs = [r["test_acc"] for r in results]

    x_pos = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    bars_train = ax.bar(x_pos - width / 2, train_accs, width, label="Train", color="steelblue")
    bars_test = ax.bar(x_pos + width / 2, test_accs, width, label="Test", color="darkorange")

    ax.set_xlabel("Model Configuration")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training vs Testing Accuracy for MLP Models")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.legend()

    for bar in bars_train:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    for bar in bars_test:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    fig.savefig("plots/mlp_accuracy_comparison.png", dpi=150)
    plt.show()
    print("Accuracy comparison saved to plots/mlp_accuracy_comparison.png")
