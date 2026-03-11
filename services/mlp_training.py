import pandas as pd
from sklearn.neural_network import MLPClassifier


def train_mlp_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    hidden_layer_configs: list[tuple] | None = None,
    activation_functions: list[str] | None = None,
    max_iter: int = 500,
    random_state: int = 42,
) -> list[dict]:
    if hidden_layer_configs is None:
        hidden_layer_configs = [(10,), (20,), (50,)]
    if activation_functions is None:
        activation_functions = ["relu", "tanh", "logistic"]

    results: list[dict] = []

    for hidden in hidden_layer_configs:
        for activation in activation_functions:
            label = f"hidden={hidden}, act={activation}"
            print(f"\nTraining MLP: {label}")

            mlp = MLPClassifier(
                hidden_layer_sizes=hidden,
                activation=activation,
                solver="adam",
                max_iter=max_iter,
                random_state=random_state,
            )
            mlp.fit(X_train, y_train)

            train_acc = mlp.score(X_train, y_train)
            test_acc = mlp.score(X_test, y_test)

            results.append(
                {
                    "hidden_layers": str(hidden),
                    "activation": activation,
                    "train_acc": train_acc,
                    "test_acc": test_acc,
                    "loss_curve": mlp.loss_curve_,
                }
            )
            print(f"  Train acc: {train_acc:.4f}  |  Test acc: {test_acc:.4f}")

    return results


def print_summary(results: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summary_df = pd.DataFrame(
        [
            {
                "Hidden Layers": r["hidden_layers"],
                "Activation": r["activation"],
                "Train Accuracy": f"{r['train_acc']:.4f}",
                "Test Accuracy": f"{r['test_acc']:.4f}",
            }
            for r in results
        ]
    )
    print(summary_df.to_string(index=False))
