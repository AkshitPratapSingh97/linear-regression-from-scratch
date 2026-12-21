"""Linear regression implemented from scratch with NumPy.

Run:
    python main.py
    python main.py --predict 500
    python main.py --iterations 3000 --samples 200
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def mean_squared_error(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def get_metrics(y_true, y_pred):
    """Return MSE, RMSE, MAE and R-squared."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    total_variation = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - float(np.sum((y_true - y_pred) ** 2)) / total_variation if total_variation else 0.0
    return {"mse": mse, "rmse": rmse, "mae": mae, "r2": r2}


def add_bias(X):
    """Add a column of ones so the bias is learned with the weights."""
    return np.column_stack((np.ones(X.shape[0]), X))


def gradient_descent(X, y, learning_rate, iterations=1500):
    """Learn parameters by minimizing mean squared error."""
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2D, y must be 1D, and both must have equal rows.")
    if learning_rate <= 0 or iterations <= 0:
        raise ValueError("learning_rate and iterations must be positive.")

    rows, columns = X.shape
    weights = np.zeros(columns, dtype=float)
    losses = []

    for _ in range(iterations):
        predictions = X @ weights
        errors = predictions - y
        gradient = (X.T @ errors) / rows
        weights -= learning_rate * gradient
        losses.append(mean_squared_error(y, X @ weights))

    return weights, losses


def create_dataset(samples=120, seed=42):
    """Create deterministic sample data; no CSV download is required."""
    if samples < 20:
        raise ValueError("Use at least 20 samples for a useful train/test split.")
    rng = np.random.default_rng(seed)
    feature = rng.uniform(100, 1000, samples)
    target = 4.5 * feature + 120 + rng.normal(0, 180, samples)
    return feature.reshape(-1, 1), target


def split_data(X, y, test_fraction=0.2, seed=42):
    """Create a reproducible train/test split."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X))
    test_size = max(1, int(round(len(X) * test_fraction)))
    test_indices = indices[:test_size]
    train_indices = indices[test_size:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def train_and_evaluate(X_train, X_test, y_train, y_test, iterations):
    """Compare learning rates on raw and standardized features."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    train_scaled = (X_train - mean) / std
    test_scaled = (X_test - mean) / std

    experiments = {
        "Unscaled": (add_bias(X_train), add_bias(X_test), [1e-8, 1e-7, 1e-6]),
        "Scaled": (add_bias(train_scaled), add_bias(test_scaled), [0.001, 0.01, 0.05]),
    }
    results = {}
    best_model = None

    for name, (train_matrix, test_matrix, rates) in experiments.items():
        results[name] = {}
        for rate in rates:
            weights, losses = gradient_descent(
                train_matrix, y_train, rate, iterations=iterations
            )
            metrics = get_metrics(y_test, test_matrix @ weights)
            results[name][rate] = {"losses": losses, **metrics}
            if name == "Scaled" and (
                best_model is None or losses[-1] < best_model["final_loss"]
            ):
                best_model = {
                    "weights": weights,
                    "learning_rate": rate,
                    "mean": mean,
                    "std": std,
                    "final_loss": losses[-1],
                }

    return results, best_model


def predict_value(value, model):
    """Predict a target for one new feature value."""
    scaled_value = (np.array([[value]], dtype=float) - model["mean"]) / model["std"]
    prediction = add_bias(scaled_value) @ model["weights"]
    return float(prediction.item())


def save_plots(results, X_test, y_test, model):
    """Save training-loss and test-set regression plots."""
    output_dir = Path("plots")
    output_dir.mkdir(exist_ok=True)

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
    fig.savefig(output_dir / "loss_comparison.png", dpi=150)
    plt.close(fig)

    order = np.argsort(X_test[:, 0])
    sorted_x = X_test[order]
    predictions = np.array([predict_value(x, model) for x in sorted_x[:, 0]])
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(X_test[:, 0], y_test, label="Test observations")
    axis.plot(sorted_x[:, 0], predictions, label="Learned regression line")
    axis.set_xlabel("Feature value")
    axis.set_ylabel("Target value")
    axis.set_title("Linear Regression: Actual vs Predicted")
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "regression_line.png", dpi=150)
    plt.close(fig)


def print_results(results, y_train, y_test):
    baseline = np.full_like(y_test, y_train.mean(), dtype=float)
    baseline_metrics = get_metrics(y_test, baseline)
    print("\nBaseline (always predicts the training-target mean)")
    print("  " + " | ".join(f"{key.upper()}: {value:.4f}" for key, value in baseline_metrics.items()))

    print("\nLearning-rate comparison (test set)")
    print(f"{'Feature type':<14} {'Rate':<14} {'MSE':>12} {'RMSE':>12} {'MAE':>12} {'R²':>10}")
    print("-" * 78)
    for name in ["Unscaled", "Scaled"]:
        for rate, metrics in results[name].items():
            print(
                f"{name:<14} {rate:<14g} {metrics['mse']:>12.2f} "
                f"{metrics['rmse']:>12.2f} {metrics['mae']:>12.2f} {metrics['r2']:>10.4f}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Linear Regression built from scratch with NumPy.")
    parser.add_argument("--iterations", type=int, default=1500, help="Gradient descent iterations (default: 1500).")
    parser.add_argument("--samples", type=int, default=120, help="Number of synthetic data points (default: 120).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data (default: 42).")
    parser.add_argument("--predict", type=float, help="Predict the target for a new feature value.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.iterations <= 0:
        raise SystemExit("--iterations must be a positive integer.")
    try:
        X, y = create_dataset(args.samples, args.seed)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    X_train, X_test, y_train, y_test = split_data(X, y, seed=args.seed)
    results, model = train_and_evaluate(
        X_train, X_test, y_train, y_test, args.iterations
    )
    print("\nLINEAR REGRESSION FROM SCRATCH")
    print(f"Dataset: {len(X)} synthetic rows | Train: {len(X_train)} | Test: {len(X_test)}")
    print(f"Iterations per experiment: {args.iterations}")
    print_results(results, y_train, y_test)
    print(f"\nBest scaled learning rate: {model['learning_rate']:g}")
    print(f"Final training loss: {model['final_loss']:.4f}")

    if args.predict is not None:
        print(f"\nPrediction for feature value {args.predict:g}: {predict_value(args.predict, model):.2f}")

    save_plots(results, X_test, y_test, model)
    print("\nPlots saved to the plots/ directory.")


if __name__ == "__main__":
    main()
