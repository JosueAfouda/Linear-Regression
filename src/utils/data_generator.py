import numpy as np

def generate_1d_data(N=100, filename='data_1d.csv'):
    """Generates 1-dimensional data for linear regression analysis."""
    with open(filename, 'w') as f:
        X = np.random.uniform(low=0, high=100, size=N)
        Y = 2 * X + 1 + np.random.normal(scale=5, size=N)
        for i in range(N):
            f.write(f"{X[i]},{Y[i]}\n")
    print(f"Generated {filename}")

def generate_2d_data(N=100, filename='data_2d.csv'):
    """Generates 2-dimensional data for linear regression analysis."""
    w = np.array([2, 3])
    with open(filename, 'w') as f:
        X = np.random.uniform(low=0, high=100, size=(N, 2))
        Y = np.dot(X, w) + 1 + np.random.normal(scale=5, size=N)
        for i in range(N):
            f.write(f"{X[i,0]},{X[i,1]},{Y[i]}\n")
    print(f"Generated {filename}")

def generate_poly_data(N=100, filename='data_poly.csv'):
    """Generates 1-dimensional polynomial data for linear regression analysis."""
    with open(filename, 'w') as f:
        X = np.random.uniform(low=0, high=100, size=N)
        X2 = X * X
        Y = 0.1 * X2 + X + 3 + np.random.normal(scale=10, size=N)
        for i in range(N):
            f.write(f"{X[i]},{Y[i]}\n")
    print(f"Generated {filename}")

if __name__ == '__main__':
    # Example usage:
    generate_1d_data(filename='../../data/data_1d.csv')
    generate_2d_data(filename='../../data/data_2d.csv')
    generate_poly_data(filename='../../data/data_poly.csv')
