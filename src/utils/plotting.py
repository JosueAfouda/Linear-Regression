import matplotlib.pyplot as plt
import numpy as np

def plot_1d_regression(X, Y, Yhat, title="1D Linear Regression"):
    """Plots 1D data with the regression line."""
    plt.figure(figsize=(8, 6))
    plt.scatter(X, Y, label='Data')
    plt.plot(X, Yhat, color='red', label='Regression Line')
    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_3d_scatter(X, Y, title="3D Data Scatter"):
    """Plots 3D data scatter."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X[:, 0], X[:, 1], Y)
    ax.set_title(title)
    ax.set_xlabel('X1')
    ax.set_ylabel('X2')
    ax.set_zlabel('Y')
    plt.show()

def plot_cost_history(costs, title="Cost History"):
    """Plots the cost history during optimization."""
    plt.figure(figsize=(8, 6))
    plt.plot(costs)
    plt.title(title)
    plt.xlabel('Iteration')
    plt.ylabel('Cost (MSE)')
    plt.grid(True)
    plt.show()

def plot_weights_comparison(true_w, learned_w, title="Weight Comparison"):
    """Compares true weights with learned weights."""
    plt.figure(figsize=(8, 6))
    plt.plot(true_w, label='True Weights')
    plt.plot(learned_w, label='Learned Weights')
    plt.title(title)
    plt.xlabel('Feature Index')
    plt.ylabel('Weight Value')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_predictions_vs_targets(Yhat, Y, title="Predictions vs. Targets"): 
    """Plots predicted values against true target values."""
    plt.figure(figsize=(8, 6))
    plt.plot(Yhat, label='Prediction')
    plt.plot(Y, label='Target')
    plt.title(title)
    plt.xlabel('Sample Index')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    plt.show()
