import unittest

import numpy as np

from main import (
    add_bias,
    create_dataset,
    get_metrics,
    gradient_descent,
    predict_value,
    split_data,
    train_and_evaluate,
)


class LinearRegressionTests(unittest.TestCase):
    def test_add_bias_adds_column_of_ones(self):
        result = add_bias(np.array([[2.0], [3.0]]))
        np.testing.assert_array_equal(result, [[1.0, 2.0], [1.0, 3.0]])

    def test_dataset_is_reproducible(self):
        X1, y1 = create_dataset(seed=10)
        X2, y2 = create_dataset(seed=10)
        np.testing.assert_array_equal(X1, X2)
        np.testing.assert_array_equal(y1, y2)

    def test_split_keeps_all_rows(self):
        X, y = create_dataset(samples=100)
        X_train, X_test, y_train, y_test = split_data(X, y)
        self.assertEqual(len(X_train) + len(X_test), 100)
        self.assertEqual(len(y_train), len(X_train))
        self.assertEqual(len(y_test), len(X_test))

    def test_gradient_descent_learns_simple_line(self):
        x = np.arange(1, 11, dtype=float).reshape(-1, 1)
        y = 3 * x[:, 0] + 2
        weights, losses = gradient_descent(add_bias(x), y, 0.01, iterations=3000)
        self.assertLess(losses[-1], losses[0])
        self.assertAlmostEqual(weights[0], 2, delta=0.2)
        self.assertAlmostEqual(weights[1], 3, delta=0.1)

    def test_metrics_for_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        metrics = get_metrics(y, y)
        self.assertAlmostEqual(metrics["mse"], 0.0)
        self.assertAlmostEqual(metrics["rmse"], 0.0)
        self.assertAlmostEqual(metrics["mae"], 0.0)
        self.assertAlmostEqual(metrics["r2"], 1.0)

    def test_new_value_prediction_is_numeric(self):
        X, y = create_dataset()
        X_train, X_test, y_train, y_test = split_data(X, y)
        _, model = train_and_evaluate(X_train, X_test, y_train, y_test, 1500)
        prediction = predict_value(500, model)
        self.assertTrue(np.isfinite(prediction))

    def test_invalid_dataset_size_is_rejected(self):
        with self.assertRaises(ValueError):
            create_dataset(samples=10)


if __name__ == "__main__":
    unittest.main()
