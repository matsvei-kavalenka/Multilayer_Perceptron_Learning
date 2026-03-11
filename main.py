import numpy as np
import pandas as pd

from services.mlp_training import print_summary, train_mlp_models
from services.visualise_data import (
    plot_distributions,
    plot_mlp_accuracy,
    plot_mlp_loss_curves,
    plot_pca_variance,
)
from utils.clean_data import apply_pca, clean_data, normalize
from utils.prepare_data import prepare_nn_data


# Load raw data
raw_df = pd.read_csv("data/titanic.csv")
print(f"Raw df records: {len(raw_df)}")
print(f"Duplicates:     {raw_df.duplicated().sum()}")
print(f"Missing values:\n{raw_df.isna().sum()[raw_df.isna().sum() > 0]}\n")

# Clean data (impute, deduplicate, clip outliers)
cleaned_df = clean_data(raw_df)
print(f"Cleaned records: {len(cleaned_df)}, nulls remaining: {cleaned_df.isna().sum().sum()}")

# Normalize distributions
minmax_df = normalize(cleaned_df)
numeric_cols = cleaned_df.select_dtypes(include="number").columns.tolist()
plot_distributions(cleaned_df, minmax_df, numeric_cols)

# PCA
transformed, pca = apply_pca(cleaned_df)
cumulative_var = np.cumsum(pca.explained_variance_ratio_)

print(f"\nPCA components: {pca.n_components_}")
for i, (ind, cum) in enumerate(
    zip(pca.explained_variance_ratio_, cumulative_var), start=1
):
    print(f"  PC{i}: {ind:.4f}  (cumulative: {cum:.4f})")

plot_pca_variance(pca)

# Prepare data for Neural Networks
print("\n" + "=" * 60)
print("DATA PREPARATION FOR NEURAL NETWORKS")
print("=" * 60)

X_train, X_test, y_train, y_test = prepare_nn_data(cleaned_df)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# Train MLP models
hidden_layer_configs = [(10,), (20,), (50,)]
results = train_mlp_models(X_train, X_test, y_train, y_test, hidden_layer_configs)

# Visualise results
plot_mlp_loss_curves(results, hidden_layer_configs)
plot_mlp_accuracy(results)
print_summary(results)

