import numpy as np
import pandas as pd
import re

def load_moore_data(filename='moore.csv'):
    """Loads and preprocesses Moore's Law data."""
    X = []
    Y = []
    non_decimal = re.compile(r'[^\d]+')

    for line in open(filename):
        r = line.split('\t')
        x = int(non_decimal.sub('', r[2].split('[')[0]))
        y = int(non_decimal.sub('', r[1].split('[')[0]))
        X.append(x)
        Y.append(y)

    X = np.array(X)
    Y = np.array(Y)
    Y = np.log(Y) # Apply log transformation for linear regression
    return X, Y

def load_systolic_data(filename='mlr02.xls'):
    """Loads and preprocesses systolic blood pressure data."""
    df = pd.read_excel(filename, engine='xlrd')
    # X1 = systolic blood pressure
    # X2 = age in years
    # X3 = weight in pounds
    Y = df['X1'].values
    X_age = df[['X2']].values # Age only
    X_weight = df[['X3']].values # Weight only
    X_both = df[['X2', 'X3']].values # Both age and weight

    # Add bias term (column of ones) to X
    X_age = np.hstack([X_age, np.ones((X_age.shape[0], 1))])
    X_weight = np.hstack([X_weight, np.ones((X_weight.shape[0], 1))])
    X_both = np.hstack([X_both, np.ones((X_both.shape[0], 1))])

    return Y, X_age, X_weight, X_both

if __name__ == '__main__':
    # Example usage:
    moore_X, moore_Y = load_moore_data(filename='../../data/moore.csv')
    print(f"Moore data shapes: X={moore_X.shape}, Y={moore_Y.shape}")

    systolic_Y, systolic_X_age, systolic_X_weight, systolic_X_both = load_systolic_data(filename='../../data/mlr02.xls')
    print(f"Systolic data shapes: Y={systolic_Y.shape}, X_age={systolic_X_age.shape}, X_weight={systolic_X_weight.shape}, X_both={systolic_X_both.shape}")
