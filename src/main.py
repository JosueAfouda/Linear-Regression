import numpy as np
import pandas as pd
from src.models.linear_regression_closed_form import LinearRegressionClosedForm, PolynomialRegressionClosedForm
from src.models.linear_regression_gd import LinearRegressionGD
from src.utils.data_generator import generate_1d_data, generate_2d_data, generate_poly_data
from src.utils.data_loader import load_moore_data, load_systolic_data
from src.utils.plotting import plot_1d_regression, plot_3d_scatter, plot_cost_history, plot_weights_comparison, plot_predictions_vs_targets

# Define data paths relative to where main.py will be executed (from project root)
DATA_PATH = './linear_regression_project/data/'

def run_1d_example():
    print("\n--- Running 1D Linear Regression Example (Closed Form) ---")
    # Generate data if not present
    generate_1d_data(filename=DATA_PATH + 'data_1d.csv')
    
    # Load data
    X_1d, Y_1d = np.loadtxt(DATA_PATH + 'data_1d.csv', delimiter=',', unpack=True)
    
    model = LinearRegressionClosedForm()
    model.fit(X_1d, Y_1d)
    Yhat = model.predict(X_1d)
    r2 = model.score(X_1d, Y_1d)
    
    print(f"1D LR Weights: {model.weights}")
    print(f"1D LR R-squared: {r2:.4f}")
    plot_1d_regression(X_1d, Y_1d, Yhat, title="1D Linear Regression (Closed Form)")

def run_2d_example():
    print("\n--- Running 2D Linear Regression Example (Closed Form) ---")
    # Generate data if not present
    generate_2d_data(filename=DATA_PATH + 'data_2d.csv')

    # Load data
    data = np.loadtxt(DATA_PATH + 'data_2d.csv', delimiter=',')
    X_2d = data[:, :-1]
    Y_2d = data[:, -1]
    
    # Add bias term for closed form solution
    X_2d_with_bias = np.hstack([X_2d, np.ones((X_2d.shape[0], 1))])

    model = LinearRegressionClosedForm()
    model.fit(X_2d_with_bias, Y_2d)
    Yhat = model.predict(X_2d_with_bias)
    r2 = model.score(X_2d_with_bias, Y_2d)

    print(f"2D LR Weights: {model.weights}")
    print(f"2D LR R-squared: {r2:.4f}")
    plot_3d_scatter(X_2d, Y_2d, title="2D Data Scatter")
    # Note: Plotting the regression plane in 3D is more complex and omitted for brevity in main.py

def run_poly_example():
    print("\n--- Running Polynomial Regression Example (Closed Form) ---")
    # Generate data if not present
    generate_poly_data(filename=DATA_PATH + 'data_poly.csv')

    # Load data
    X_poly, Y_poly = np.loadtxt(DATA_PATH + 'data_poly.csv', delimiter=',', unpack=True)

    model = PolynomialRegressionClosedForm(degree=2)
    model.fit(X_poly, Y_poly)
    Yhat = model.predict(X_poly)
    r2 = model.score(X_poly, Y_poly)

    print(f"Poly LR Weights: {model.weights}")
    print(f"Poly LR R-squared: {r2:.4f}")
    
    # For plotting, create a smooth line for the polynomial fit
    x_line = np.linspace(X_poly.min(), X_poly.max(), 100)
    model_for_plot = PolynomialRegressionClosedForm(degree=2)
    # Need to fit again to get weights for the plotting model
    model_for_plot.fit(X_poly, Y_poly)
    y_line = model_for_plot.predict(x_line)
    
    plt.figure(figsize=(8, 6))
    plt.scatter(X_poly, Y_poly, label='Data')
    plt.plot(x_line, y_line, color='red', label='Polynomial Fit')
    plt.title("Polynomial Regression (Closed Form)")
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    plt.show()

def run_gd_example():
    print("\n--- Running Linear Regression Example (Gradient Descent) ---")
    # Using a simple synthetic dataset for GD demonstration
    N = 100
    D = 3
    X_gd = np.zeros((N, D))
    X_gd[:,0] = 1 # bias term
    X_gd[:50,1] = 1
    X_gd[50:,2] = 1
    Y_gd = np.array([0]*50 + [1]*50)

    model = LinearRegressionGD(learning_rate=0.001, n_iterations=1000)
    model.fit(X_gd, Y_gd)
    Yhat = model.predict(X_gd)
    r2 = model.score(X_gd, Y_gd)

    print(f"GD LR Final weights: {model.weights}")
    print(f"GD LR R-squared: {r2:.4f}")
    plot_cost_history(model.costs, title="Cost History (Gradient Descent)")
    plot_predictions_vs_targets(Yhat, Y_gd, title="GD Predictions vs. Targets")

def run_l1_example():
    print("\n--- Running Linear Regression Example (L1 Regularization) ---")
    N = 50
    D = 50
    X_l1 = (np.random.random((N, D)) - 0.5)*10
    true_w = np.array([1, 0.5, -0.5] + [0]*(D - 3))
    Y_l1 = X_l1 @ true_w + np.random.randn(N)*0.5

    model = LinearRegressionGD(learning_rate=0.001, n_iterations=500, l1_lambda=10.0)
    model.fit(X_l1, Y_l1)
    
    print(f"L1 LR Learned weights (first 5): {model.weights[:5]}")
    print(f"L1 LR R-squared: {model.score(X_l1, Y_l1):.4f}")
    plot_weights_comparison(true_w, model.weights, title="L1 Regularization: True vs. Learned Weights")

def run_l2_example():
    print("\n--- Running Linear Regression Example (L2 Regularization) ---")
    N = 50
    X_l2_orig = np.linspace(0,10,N)
    Y_l2 = 0.5*X_l2_orig + np.random.randn(N)
    Y_l2[-1] += 30 # Add outliers
    Y_l2[-2] += 30
    X_l2 = np.vstack([np.ones(N), X_l2_orig]).T # Add bias term

    model = LinearRegressionGD(learning_rate=0.001, n_iterations=500, l2_lambda=1000.0)
    model.fit(X_l2, Y_l2)
    Yhat_l2 = model.predict(X_l2)

    print(f"L2 LR Learned weights: {model.weights}")
    print(f"L2 LR R-squared: {model.score(X_l2, Y_l2):.4f}")
    
    plt.figure(figsize=(8, 6))
    plt.scatter(X_l2_orig, Y_l2, label='Data with Outliers')
    plt.plot(X_l2_orig, Yhat_l2, color='red', label='L2 Regularized Fit')
    plt.title("L2 Regularization with Outliers")
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    plt.show()

def run_moore_example():
    print("\n--- Running Moore's Law Example (Closed Form) ---")
    X_moore, Y_moore = load_moore_data(filename=DATA_PATH + 'moore.csv')
    
    model = LinearRegressionClosedForm()
    model.fit(X_moore, Y_moore)
    Yhat = model.predict(X_moore)
    r2 = model.score(X_moore, Y_moore)

    print(f"Moore's Law LR Weights: {model.weights}")
    print(f"Moore's Law LR R-squared: {r2:.4f}")
    plot_1d_regression(X_moore, Y_moore, Yhat, title="Moore's Law Linear Regression (log scale)")
    
    # Calculate doubling time
    a = model.weights[1] # Slope
    doubling_time = np.log(2) / a
    print(f"Time to double transistor count: {doubling_time:.2f} years")

def run_systolic_example():
    print("\n--- Running Systolic Blood Pressure Example (Closed Form) ---")
    Y_sys, X_age, X_weight, X_both = load_systolic_data(filename=DATA_PATH + 'mlr02.xls')

    # Age only
    model_age = LinearRegressionClosedForm()
    model_age.fit(X_age, Y_sys)
    r2_age = model_age.score(X_age, Y_sys)
    print(f"R-squared (Age only): {r2_age:.4f}")

    # Weight only
    model_weight = LinearRegressionClosedForm()
    model_weight.fit(X_weight, Y_sys)
    r2_weight = model_weight.score(X_weight, Y_sys)
    print(f"R-squared (Weight only): {r2_weight:.4f}")

    # Both age and weight
    model_both = LinearRegressionClosedForm()
    model_both.fit(X_both, Y_sys)
    r2_both = model_both.score(X_both, Y_sys)
    print(f"R-squared (Age and Weight): {r2_both:.4f}")

if __name__ == '__main__':
    import matplotlib.pyplot as plt # Import here to avoid circular dependency with plotting.py
    
    run_1d_example()
    run_2d_example()
    run_poly_example()
    run_gd_example()
    run_l1_example()
    run_l2_example()
    run_moore_example()
    run_systolic_example()
