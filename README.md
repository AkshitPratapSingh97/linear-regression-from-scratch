# Linear Regression from Scratch

A beginner-friendly machine-learning project that implements **simple linear regression using NumPy and gradient descent**. The model training algorithm is written from scratch; scikit-learn is not used by the main program.

No external CSV file is needed. The project creates a small, reproducible synthetic dataset so anyone can run it immediately.

## Features

- Generates reproducible sample data with NumPy.
- Splits observations into training and testing sets.
- Implements the linear regression training loop with gradient descent.
- Compares three learning rates with raw and standardized features.
- Calculates MSE, RMSE, MAE and R-squared.
- Compares the trained model with a simple mean-prediction baseline.
- Predicts a target for a new input supplied on the command line.
- Saves loss curves and a regression-line visualization.
- Includes automated unit tests.
- Includes an optional scikit-learn benchmark for comparison only.

## Project structure

```text
linear-regression-from-scratch/
├── main.py
├── test_main.py
├── benchmark.py
├── requirements.txt
├── requirements-sklearn.txt
├── .gitignore
├── LICENSE
├── README.md
└── plots/                  # Generated automatically when main.py runs
    ├── loss_comparison.png
    └── regression_line.png
```

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib

## Setup and run

Clone the repository and enter its folder:

```bash
git clone https://github.com/AkshitPratapSingh97/linear-regression-from-scratch.git
cd linear-regression-from-scratch
```

Create and activate a virtual environment (recommended):

**Windows (Command Prompt):**
```bash
py -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies and run:

```bash
python -m pip install -r requirements.txt
python main.py
```

On Windows, you can use `py main.py` if `python` is not the recognized command.

## Make a prediction

After training, pass a feature value using `--predict`:

```bash
python main.py --predict 500
```

The program trains the model and prints its predicted target for the input value. This is a demonstration using the same synthetic relationship as the generated sample data.

## Customize the experiment

```bash
python main.py --iterations 3000
python main.py --samples 200 --seed 7
python main.py --samples 200 --iterations 2500 --predict 750
```

- `--iterations`: number of gradient descent updates per experiment.
- `--samples`: number of generated observations (minimum 20).
- `--seed`: random seed, allowing the experiment to be reproduced.
- `--predict`: optional feature value for a prediction after training.

## How it works

### 1. Linear regression

For one input feature, the model is:

```text
y_hat = w*x + b
```

- `x` is the input feature.
- `w` is the weight (slope).
- `b` is the bias (intercept).
- `y_hat` is the predicted output.

The implementation adds a column of ones to the feature matrix, allowing the bias and weight to be learned together.

### 2. Mean squared error

The model measures prediction error using:

```text
MSE = (1/n) * sum((y_predicted - y_actual)^2)
```

The goal of training is to reduce this loss.

### 3. Gradient descent

Gradient descent repeatedly updates the parameters in the direction that reduces the loss:

```text
weights = weights - learning_rate * gradient
```

The learning rate controls the size of each update. A rate that is too small can learn slowly; a rate that is too large can make training unstable.

### 4. Feature scaling

The scaled experiment standardizes each feature using the training-set mean and standard deviation:

```text
x_scaled = (x - training_mean) / training_standard_deviation
```

The same training mean and standard deviation are applied to test data and new predictions. This avoids using test-set information while fitting the preprocessing step.

### 5. Evaluation metrics

- **MSE:** average squared prediction error.
- **RMSE:** square root of MSE, expressed in the target's units.
- **MAE:** average absolute prediction error.
- **R-squared (R²):** compares the model with predicting the test-set mean; values closer to 1 indicate a better fit.
- **Baseline:** a simple model that always predicts the mean target value from the training set.

Lower MSE, RMSE and MAE are better. R² is interpreted relative to the baseline and can be negative when predictions are poor.

## Visualizations

Running `main.py` creates:

- `plots/loss_comparison.png` — training loss over iterations for the tested learning rates, with and without feature scaling.
- `plots/regression_line.png` — test observations and the best scaled model's regression line.

## Optional scikit-learn comparison

The main project does not use scikit-learn to train its model. To compare the from-scratch implementation with a standard library implementation, install the optional dependency:

```bash
python -m pip install -r requirements-sklearn.txt
python benchmark.py
```

This comparison uses the same generated data and train/test split. It is included as a reference, not as part of the from-scratch training implementation.

## Run the tests

```bash
python -m unittest -v
```

## Dataset note and limitations

The dataset is **synthetically generated** by the program with a known approximate linear relationship and random noise. It is not collected from people, businesses, sensors or another real-world source. The purpose is to understand and demonstrate the algorithm, not to claim real-world predictive performance.

This project focuses on one input feature and ordinary linear regression. It is an educational implementation, not a production-ready prediction service.

## Learning outcomes

By completing this project, you can demonstrate an understanding of:
- Features, targets, training data and test data.
- Linear regression parameters (weight and bias).
- Mean squared error and gradient descent.
- Learning-rate selection and convergence.
- Feature standardization and data leakage prevention.
- Regression evaluation metrics and baseline comparison.
- Making predictions for unseen input values.

## Author

**Akshit Pratap Singh**

GitHub: [@AkshitPratapSingh97](https://github.com/AkshitPratapSingh97)
