"""Optional comparison against scikit-learn's LinearRegression.

Install with: python -m pip install -r requirements-sklearn.txt
Run with:     python benchmark.py
"""
import numpy as np

from main import create_dataset, get_metrics, split_data, train_and_evaluate


def main():
    try:
        from sklearn.linear_model import LinearRegression
    except ImportError as error:
        raise SystemExit(
            "scikit-learn is optional. Install it with: "
            "python -m pip install -r requirements-sklearn.txt"
        ) from error

    X, y = create_dataset()
    X_train, X_test, y_train, y_test = split_data(X, y)
    _, scratch_model = train_and_evaluate(X_train, X_test, y_train, y_test, 1500)

    scratch_predictions = (
        np.column_stack((
            np.ones(len(X_test)),
            (X_test - scratch_model["mean"]) / scratch_model["std"],
        ))
        @ scratch_model["weights"]
    )
    sklearn_model = LinearRegression()
    sklearn_model.fit(X_train, y_train)
    sklearn_predictions = sklearn_model.predict(X_test)

    print("Same synthetic dataset and same train/test split")
    print("\nFrom-scratch model:")
    for name, value in get_metrics(y_test, scratch_predictions).items():
        print(f"  {name.upper():<6}: {value:.4f}")

    print("\nScikit-learn LinearRegression:")
    for name, value in get_metrics(y_test, sklearn_predictions).items():
        print(f"  {name.upper():<6}: {value:.4f}")


if __name__ == "__main__":
    main()
