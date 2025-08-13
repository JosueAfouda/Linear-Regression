import numpy as np
from src.models.linear_regression_closed_form import calculate_r_squared # Import R-squared calculation

class LinearRegressionGD:
    """Implements Linear Regression using Gradient Descent."""

    def __init__(self, learning_rate=0.001, n_iterations=1000, l1_lambda=0.0, l2_lambda=0.0):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.l1_lambda = l1_lambda
        self.l2_lambda = l2_lambda
        self.weights = None
        self.costs = []

    def fit(self, X, Y):
        """Fits the linear regression model using gradient descent.

        Args:
            X (np.array): Input features. Assumes bias term is already added.
            Y (np.array): Target values.
        """
        N, D = X.shape
        self.weights = np.random.randn(D) / np.sqrt(D) # Initialize weights

        for i in range(self.n_iterations):
            Yhat = X @ self.weights
            delta = Yhat - Y

            # Calculate gradient
            gradient = X.T @ delta

            # Add regularization terms to gradient
            if self.l1_lambda > 0:
                gradient += self.l1_lambda * np.sign(self.weights)
            if self.l2_lambda > 0:
                gradient += self.l2_lambda * self.weights

            # Update weights
            self.weights -= self.learning_rate * gradient

            # Calculate and store cost (MSE)
            mse = delta.dot(delta) / N
            self.costs.append(mse)

    def predict(self, X):
        """Makes predictions using the fitted model.

        Args:
            X (np.array): Input features. Assumes bias term is already added.

        Returns:
            np.array: Predicted values.
        """
        if self.weights is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        return X @ self.weights

    def score(self, X, Y):
        """Returns the R-squared score of the model."""
        Yhat = self.predict(X)
        return calculate_r_squared(Y, Yhat)


if __name__ == '__main__':
    # Example usage with synthetic data (similar to gradient_descent.py)
    print("\n--- Linear Regression with Gradient Descent Example ---")
    N = 100
    D = 3
    X_gd = np.zeros((N, D))
    X_gd[:,0] = 1 # bias term
    X_gd[:50,1] = 1
    X_gd[50:,2] = 1
    Y_gd = np.array([0]*50 + [1]*50)

    model_gd = LinearRegressionGD(learning_rate=0.001, n_iterations=1000)
    model_gd.fit(X_gd, Y_gd)
    Yhat_gd = model_gd.predict(X_gd)
    r2_gd = model_gd.score(X_gd, Y_gd)
    print(f"Final weights: {model_gd.weights}")
    print(f"R-squared: {r2_gd:.4f}")

    # Example with L1 Regularization
    print("\n--- Linear Regression with L1 Regularization Example ---")
    N_l1 = 50
    D_l1 = 50
    X_l1 = (np.random.random((N_l1, D_l1)) - 0.5)*10
    true_w_l1 = np.array([1, 0.5, -0.5] + [0]*(D_l1 - 3))
    Y_l1 = X_l1 @ true_w_l1 + np.random.randn(N_l1)*0.5

    model_l1 = LinearRegressionGD(learning_rate=0.001, n_iterations=500, l1_lambda=10.0)
    model_l1.fit(X_l1, Y_l1)
    print(f"True weights (first 5): {true_w_l1[:5]}")
    print(f"Learned weights (first 5): {model_l1.weights[:5]}")
    print(f"R-squared: {model_l1.score(X_l1, Y_l1):.4f}")

    # Example with L2 Regularization
    print("\n--- Linear Regression with L2 Regularization Example ---")
    N_l2 = 50
    X_l2 = np.linspace(0,10,N_l2)
    Y_l2 = 0.5*X_l2 + np.random.randn(N_l2)
    Y_l2[-1] += 30 # Add outliers
    Y_l2[-2] += 30
    X_l2 = np.vstack([np.ones(N_l2), X_l2]).T # Add bias term

    model_l2 = LinearRegressionGD(learning_rate=0.001, n_iterations=500, l2_lambda=1000.0)
    model_l2.fit(X_l2, Y_l2)
    print(f"Learned weights: {model_l2.weights}")
    print(f"R-squared: {model_l2.score(X_l2, Y_l2):.4f}")
