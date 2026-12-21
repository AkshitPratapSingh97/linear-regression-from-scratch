import os
import numpy as np
import matplotlib.pyplot as plt


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def gradient_descent(X, y, learning_rate, iterations=1500):
    rows, columns = X.shape
    weights = np.zeros(columns)
    losses = []

    for _ in range(iterations):
        predictions = X @ weights
        errors = predictions - y
        gradient = (X.T @ errors) / rows
        weights -= learning_rate * gradient
        losses.append(mean_squared_error(y, X @ weights))

    return weights, losses


def add_bias(X):
    return np.column_stack((np.ones(X.shape[0]), X))


def get_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    total_variation = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (np.sum((y_true - y_pred) ** 2) / total_variation)
    return mse, rmse, mae, r2


def main():
    os.makedirs("plots", exist_ok=True)

    # Create a small, reproducible dataset.
    rng = np.random.default_rng(42)
    feature = rng.uniform(100, 1000, 120)
    target = 4.5 * feature + 120 + rng.normal(0, 180, 120)

    # Use the same train-test split for both experiments.
    indices = rng.permutation(len(feature))
    train_indices = indices[:96]
    test_indices = indices[96:]

    x_train = feature[train_indices].reshape(-1, 1)
    x_test = feature[test_indices].reshape(-1, 1)
    y_train = target[train_indices]
    y_test = target[test_indices]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train_scaled = (x_train - mean) / std
    x_test_scaled = (x_test - mean) / std

    experiments = {
        "Unscaled": (add_bias(x_train), add_bias(x_test), [1e-8, 1e-7, 1e-6]),
        "Scaled": (add_bias(x_train_scaled), add_bias(x_test_scaled), [0.001, 0.01, 0.05]),
    }

    results = {}
    best_models = {}

    for name, (train_X, test_X, learning_rates) in experiments.items():
        results[name] = {}
        best_loss = float("inf")

        for rate in learning_rates:
            weights, losses = gradient_descent(train_X, y_train, rate)
            predictions = test_X @ weights
            mse, rmse, mae, r2 = get_metrics(y_test, predictions)

            results[name][rate] = {
                "losses": losses,
                "mse": mse,
                "rmse": rmse,
                "mae": mae,
                "r2": r2,
            }

            if losses[-1] < best_loss:
                best_loss = losses[-1]
                best_models[name] = (weights, rate)

    # Compare loss curves for all learning rates.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for axis, name in zip(axes, ["Unscaled", "Scaled"]):
        for rate, result in results[name].items():
            axis.plot(result["losses"], label=f"Learning rate = {rate:g}")
        axis.set_title(f"{name} features")
        axis.set_xlabel("Iteration")
        axis.set_ylabel("Training loss (MSE)")
        axis.legend()
        axis.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("plots/loss_comparison.png", dpi=150)
    plt.close(fig)

    # Draw the regression line using the best scaled model.
    best_weights, best_rate = best_models["Scaled"]
    sorted_indices = np.argsort(x_test[:, 0])
    sorted_x = x_test[sorted_indices]
    sorted_y = y_test[sorted_indices]
    sorted_scaled_x = (sorted_x - mean) / std
    line_predictions = add_bias(sorted_scaled_x) @ best_weights

    plt.figure(figsize=(7, 5))
    plt.scatter(sorted_x[:, 0], sorted_y, label="Test data")
    plt.plot(sorted_x[:, 0], line_predictions, label="Predicted regression line")
    plt.xlabel("Feature value")
    plt.ylabel("Target value")
    plt.title("Linear Regression: Actual vs Predicted")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/regression_line.png", dpi=150)
    plt.close()

    baseline_predictions = np.full_like(y_test, y_train.mean())
    baseline_mse, baseline_rmse, baseline_mae, baseline_r2 = get_metrics(
        y_test, baseline_predictions
    )

    print("\nTest-set baseline (predicting the training mean)")
    print(f"MSE: {baseline_mse:.2f} | RMSE: {baseline_rmse:.2f} | "
          f"MAE: {baseline_mae:.2f} | R2: {baseline_r2:.4f}")

    print("\nLearning rate comparison")
    print("-" * 82)
    print(f"{'Feature type':<14} {'Learning rate':<16} {'MSE':<12} "
          f"{'RMSE':<12} {'MAE':<12} {'R2':<10}")

    for name in ["Unscaled", "Scaled"]:
        for rate, result in results[name].items():
            print(
                f"{name:<14} {rate:<16g} {result['mse']:<12.2f} "
                f"{result['rmse']:<12.2f} {result['mae']:<12.2f} "
                f"{result['r2']:<10.4f}"
            )

    print(f"\nBest scaled learning rate: {best_rate:g}")
    print("Plots saved in the plots/ folder.")


if __name__ == "__main__":
    main()
