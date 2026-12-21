# Linear Regression from Scratch

A beginner-friendly implementation of **linear regression using NumPy and gradient descent**. The model is written from scratch; no machine-learning library is used to train it.

## What this project does

- Creates a small, reproducible sample dataset.
- Splits the data into training and testing sets.
- Trains linear regression with gradient descent.
- Tests three learning rates on both scaled and unscaled features.
- Compares models using MSE, RMSE and MAE.
- Saves loss curves and a regression-line plot.

The sample data represents a simple relationship between a feature value and a target value. It is generated inside the program, so no external dataset download is needed.

## Project structure

```text
linear-regression-from-scratch/
├── main.py
├── requirements.txt
├── .gitignore
└── plots/                 # Created when the program runs
    ├── loss_comparison.png
    └── regression_line.png
```

## Requirements

- Python 3.9 or newer
- NumPy
- Matplotlib

## Run the project

Clone the repository:

```bash
git clone https://github.com/AkshitPratapSingh97/linear-regression-from-scratch.git
cd linear-regression-from-scratch
```

Install the libraries:

```bash
pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

The terminal displays the learning-rate comparison and evaluation metrics. The `plots/` folder is created automatically.

## How it works

### 1. Linear regression

The model predicts a value using:

```text
prediction = weight × input + bias
```

The weight controls the slope of the line, while the bias shifts the line up or down.

### 2. Gradient descent

Gradient descent updates the weight and bias repeatedly to reduce the prediction error. The learning rate controls the size of each update.

### 3. Feature scaling

The scaled experiment standardizes the feature using the training-set mean and standard deviation. The same training values are used to scale the test data, avoiding information from the test set leaking into training.

### 4. Evaluation

- **MSE:** Average squared prediction error.
- **RMSE:** Square root of MSE, in the target's units.
- **MAE:** Average absolute prediction error.

Lower values indicate smaller prediction errors.

## Output plots

- `loss_comparison.png`: Training loss for three learning rates, with and without feature scaling.
- `regression_line.png`: Test observations and the regression line from the best scaled model.

## Note

This is a learning project using generated sample data. The results demonstrate the implementation and the effect of feature scaling; they are not results from a real-world dataset.
