import numpy as np

def calculate_r_squared(Y, Yhat):
    """Calculates the R-squared (coefficient of determination)."""
    d1 = Y - Yhat
    d2 = Y - Y.mean()
    r2 = 1 - d1.dot(d1) / d2.dot(d2)
    return r2

class LinearRegressionClosedForm:
    """Implements Linear Regression using closed-form solutions."""

    def __init__(self):
        self.weights = None

    def fit(self, X, Y):
        """Fits the linear regression model.

        Args:
            X (np.array): Input features. Assumes bias term is already added if needed.
            Y (np.array): Target values.
        """
        # Add bias term if not already present (for 1D case, or if not explicitly added)
        if X.ndim == 1 or (X.ndim == 2 and X.shape[1] == 1):
            X = np.vstack([np.ones(X.shape[0]), X]).T

        # Closed-form solution: w = (X^T X)^-1 X^T Y
        self.weights = np.linalg.solve(X.T @ X, X.T @ Y)

    def predict(self, X):
        """Makes predictions using the fitted model.

        Args:
            X (np.array): Input features. Assumes bias term is already added if needed.

        Returns:
            np.array: Predicted values.
        """
        # Add bias term if not already present (for 1D case, or if not explicitly added)
        if X.ndim == 1 or (X.ndim == 2 and X.shape[1] == 1):
            X = np.vstack([np.ones(X.shape[0]), X]).T
            
        if self.weights is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        return X @ self.weights

    def score(self, X, Y):
        """Returns the R-squared score of the model."""
        Yhat = self.predict(X)
        return calculate_r_squared(Y, Yhat)

class PolynomialRegressionClosedForm(LinearRegressionClosedForm):
    """Implements Polynomial Regression using closed-form solutions.
    Inherits from LinearRegressionClosedForm and adds feature transformation.
    """
    def __init__(self, degree=2):
        super().__init__()
        self.degree = degree

    def _transform_features(self, X):
        """Transforms input features into polynomial features."""
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Start with bias term (X^0) and X^1
        X_poly = np.ones((X.shape[0], 1))
        for d in range(1, self.degree + 1):
            X_poly = np.hstack((X_poly, X**d))
        return X_poly

    def fit(self, X, Y):
        """Fits the polynomial regression model."""
        X_transformed = self._transform_features(X)
        super().fit(X_transformed, Y)

    def predict(self, X):
        """Makes predictions using the fitted polynomial model."""
        X_transformed = self._transform_features(X)
        return super().predict(X_transformed)

    def score(self, X, Y):
        """Returns the R-squared score of the polynomial model."""
        Yhat = self.predict(X)
        return calculate_r_squared(Y, Yhat)


if __name__ == '__main__':
    # Example usage with 1D data
    print("\n--- 1D Linear Regression Example ---")
    X_1d = np.array([1, 2, 3, 4, 5])
    Y_1d = np.array([2, 4, 5, 4, 5])
    
    model_1d = LinearRegressionClosedForm()
    model_1d.fit(X_1d, Y_1d)
    Yhat_1d = model_1d.predict(X_1d)
    r2_1d = model_1d.score(X_1d, Y_1d)
    print(f"Weights: {model_1d.weights}")
    print(f"R-squared: {r2_1d:.4f}")

    # Example usage with 2D data (multiple linear regression)
    print("\n--- 2D Linear Regression Example ---")
    X_2d = np.array([[1, 2], [2, 3], [3, 4], [4, 5], [5, 6]])
    Y_2d = np.array([5, 7, 9, 11, 13])
    
    # Add bias term manually for this example, as fit expects it or adds for 1D
    X_2d_with_bias = np.hstack([X_2d, np.ones((X_2d.shape[0], 1))])
    
    model_2d = LinearRegressionClosedForm()
    model_2d.fit(X_2d_with_bias, Y_2d)
    Yhat_2d = model_2d.predict(X_2d_with_bias)
    r2_2d = model_2d.score(X_2d_with_bias, Y_2d)
    print(f"Weights: {model_2d.weights}")
    print(f"R-squared: {r2_2d:.4f}")

    # Example usage with Polynomial data
    print("\n--- Polynomial Regression Example ---")
    X_poly_data = np.array([1, 2, 3, 4, 5])
    Y_poly_data = np.array([1, 4, 9, 16, 25]) # y = x^2

    model_poly = PolynomialRegressionClosedForm(degree=2)
    model_poly.fit(X_poly_data, Y_poly_data)
    Yhat_poly = model_poly.predict(X_poly_data)
    r2_poly = model_poly.score(X_poly_data, Y_poly_data)
    print(f"Weights: {model_poly.weights}")
    print(f"R-squared: {r2_poly:.4f}")
