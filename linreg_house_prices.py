r"""
Project 1: linear regression from scratch on Kaggle house prices.

Work through the TODOs step by step (see README.md). After each step, run:
    python 01_linear_regression\linreg_house_prices.py
Steps you haven't finished yet are skipped with a message, so you can
run the file at any time.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = Path(__file__).parent / "data" / "train.csv"

# A few numeric columns that matter a lot for price. Add more later if you like!
FEATURES = ["OverallQual", "GrLivArea", "GarageCars", "TotalBsmtSF", "YearBuilt"]
TARGET = "SalePrice"


# ---------------------------------------------------------------------------
# Step 1: load and look at the data (given; read it, then poke around)
# ---------------------------------------------------------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)
    print(df.shape, "rows x columns")
    print(df[FEATURES + [TARGET]].describe().round(1))
    print("missing values:\n", df[FEATURES].isna().sum())
    X = df[FEATURES].to_numpy(dtype=float)   # shape (n, 5)
    y = df[TARGET].to_numpy(dtype=float)     # shape (n,)
    return X, y


# ---------------------------------------------------------------------------
# Step 2: train/test split
# ---------------------------------------------------------------------------
def train_test_split(X, y, test_fraction=0.2, seed=0):
    """Shuffle the rows, then put test_fraction of them in the test set.

    Hints:
      - rng = np.random.default_rng(seed); idx = rng.permutation(len(X))
      - n_test = int(len(X) * test_fraction)
      - X[idx[:n_test]] picks those rows (works on y too)
    Return: X_train, X_test, y_train, y_test
    """
    #raise NotImplementedError
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_fraction)
    X_train = X[idx[n_test:]]  # : at the front does the first 20%, and : at the end does the remaining 80% 
    X_test = X[idx[:n_test]]
    y_train = y[idx[n_test:]]
    y_test = y[idx[:n_test]]
    
    return X_train, X_test, y_train, y_test




# ---------------------------------------------------------------------------
# Step 3: standardize features
# ---------------------------------------------------------------------------
def standardize(X_train, X_test):
    """Make every column have mean 0 and std 1.

    IMPORTANT: compute mean and std from X_train ONLY (axis=0 = per column),
    then apply the same numbers to both. Using test data here is "cheating"
    (it's called data leakage).
    Return: X_train_scaled, X_test_scaled
    """
    scaled_rows = []
    for value in X_train:
        scaled_rows.append((value - X_train.mean(axis=0)) / X_train.std(axis=0))
    X_train_scaled = np.array(scaled_rows)
    X_test_scaled = (X_test - X_train.mean(axis=0)) / X_train.std(axis=0)
    return X_train_scaled, X_test_scaled


# ---------------------------------------------------------------------------
# Step 4: the model, the loss, the gradients, the training loop
# ---------------------------------------------------------------------------
def predict(X, w, b):
    """y_hat for every row at once. Shape (n,). One line with @."""
    return (X @ w) + b


def mse(y_hat, y, w=None, lam=0.0):
    """Mean squared error.
    Step 8: also add lam * sum(w**2) when lam > 0.
    """
    temp = y_hat - y
    temp = temp * temp
    temp = temp.mean(axis=0)
    temp += (lam * sum(w**2))
    return temp


def gradients(X, y, y_hat, w, lam=0.0):
    """Return (dw, db).
      dw = (2/n) * X.T @ (y_hat - y)     shape (n_features,)
      db = (2/n) * sum(y_hat - y)        a float
    Step 8: add 2 * lam * w to dw (not to db).
    Ask yourself: why X.T? Check the shapes!
    """
    error = y_hat - y
    n = len(y)
    dw = ((2/n) * (X.T @ (error))) + (2 * lam * w)
    db = (2/n) * np.sum(error)
    return dw, db


def train(X, y, lr=0.1, epochs=1000, lam=0.0):
    """Gradient descent. Same loop as step 0, but w is now a vector.
    Start with w = np.zeros(X.shape[1]) and b = 0.0.
    Return: w, b, loss_history (a list of floats)
    """
    w = np.zeros(X.shape[1])
    b = 0.0
    loss_history = []
    for epoch in range(epochs):
        y_hat = X @ w + b
        loss_history.append(mse(y_hat, y, w, lam))
        dw, db = gradients(X, y, y_hat, w, lam)
        w = w - lr * dw
        b = b - lr * db
    return w, b, loss_history


# ---------------------------------------------------------------------------
# Step 7: polynomial features
# ---------------------------------------------------------------------------
def add_polynomial_features(X, degree):
    """Return X with extra columns X**2, X**3, ..., X**degree added.
    Hint: np.hstack([X ** d for d in range(1, degree + 1)])
    (Do this BEFORE standardize, since big powers have huge scales.)
    """
    # Example with 2 houses, 2 features, degree 3:
    #     X = [[2, 10],           result = [[2, 10,  4, 100,  8, 1000],
    #          [3, 20]]                     [3, 20,  9, 400, 27, 8000]]
    #                                         X**1    X**2     X**3
    #
    # range(1, degree + 1) -> 1, 2, ..., degree   (range stops BEFORE its end,
    #                                               hence the + 1)
    powers = []
    for d in range(1, degree + 1):
        # X ** d raises EVERY element to the power d (element-wise, like *).
        # The shape stays (n, 5): same houses, same features, just powered.
        powers.append(X ** d)

    # np.hstack glues arrays side by side ("horizontal stack"): they must
    # have the same number of rows, and their columns get added together.
    #   [(n, 5), (n, 5), ..., (n, 5)]  ->  (n, 5 * degree)
    # Column order: all 5 features to the 1st power, then all 5 squared, ...
    #
    # Why this lets a LINEAR model fit curves: predict() still does X @ w + b,
    # so the model is linear in the WEIGHTS. But if one column is area**2,
    # then price can bend with area. The model doesn't know or care what the
    # columns mean; it just finds the best weight for each one.
    #
    # Note degree=1 gives back X unchanged, which is the Step 4 model.
    return np.hstack(powers)

    # The same thing in one line (the docstring hint), once the loop makes sense:
    #   return np.hstack([X ** d for d in range(1, degree + 1)])


# ---------------------------------------------------------------------------
# Driver code (given). Read it to see how your pieces fit together.
# ---------------------------------------------------------------------------
def rmse_dollars(X, y, w, b):
    """Root MSE is in the same units as price, so it's easier to read."""
    return np.sqrt(np.mean((predict(X, w, b) - y) ** 2))


def run(step_name, fn):
    try:
        return fn()
    except NotImplementedError:
        print(f"\n[{step_name}] not done yet; skipping the rest.")
        raise SystemExit


def main():
    if not DATA_PATH.exists():
        print(f"Put Kaggle's train.csv at {DATA_PATH} (see README Step 1).")
        return

    X, y = load_data()

    X_tr, X_te, y_tr, y_te = run("Step 2", lambda: train_test_split(X, y))
    print(f"\nStep 2: train {X_tr.shape}, test {X_te.shape}")

    X_tr_s, X_te_s = run("Step 3", lambda: standardize(X_tr, X_te))
    print("Step 3: train column means (should be ~0):", X_tr_s.mean(axis=0).round(3))
    print("        train column stds  (should be ~1):", X_tr_s.std(axis=0).round(3))

    w, b, history = run("Step 4", lambda: train(X_tr_s, y_tr, lr=0.1, epochs=1000))
    print("\nStep 4: learned weights:")
    for name, wi in zip(FEATURES, w):
        print(f"  {name:12s} {wi:12.1f}")
    print(f"  bias         {b:12.1f}")
    print(f"  train RMSE ${rmse_dollars(X_tr_s, y_tr, w, b):,.0f}   "
          f"test RMSE ${rmse_dollars(X_te_s, y_te, w, b):,.0f}")

    # Step 5: loss curve
    plt.plot(history)
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("train MSE")
    plt.title("Step 5: loss curve (try lr = 0.001 and lr = 1.1 too)")
    plt.show()

    # Step 6: compare with scikit-learn
    from sklearn.linear_model import LinearRegression
    sk = LinearRegression().fit(X_tr_s, y_tr)
    print("\nStep 6: yours vs sklearn (should nearly match)")
    for name, mine, theirs in zip(FEATURES, w, sk.coef_):
        print(f"  {name:12s} {mine:12.1f} {theirs:12.1f}")
    print(f"  bias         {b:12.1f} {sk.intercept_:12.1f}")

    # Step 6b: the "normal equation" from Lecture 1: w = (X^T X)^-1 X^T y
    # (You wrote this in Lesson 8, ex10.) Add a column of ones for the bias.
    X1 = np.hstack([np.ones((len(X_tr_s), 1)), X_tr_s])
    w_exact = np.linalg.solve(X1.T @ X1, X1.T @ y_tr)
    print("\nStep 6b: normal equation bias and weights (should match too):")
    print("  ", np.round(w_exact, 1))

    # Step 7: overfitting. A small training set makes it easy to see.
    small = 60
    print(f"\nStep 7: polynomial degree vs error (training on only {small} houses)")
    print(" degree   train RMSE    test RMSE")
    for degree in [1, 2, 3, 5, 8]:
        P_tr = run("Step 7", lambda: add_polynomial_features(X_tr[:small], degree))
        P_te = add_polynomial_features(X_te, degree)
        P_tr, P_te = standardize(P_tr, P_te)
        w7, b7, _ = train(P_tr, y_tr[:small], lr=0.05, epochs=20000)
        print(f"   {degree:2d}   {rmse_dollars(P_tr, y_tr[:small], w7, b7):11,.0f}  "
              f"{rmse_dollars(P_te, y_te, w7, b7):11,.0f}")

    # Step 8: ridge regularization on the most overfit model
    degree = 8
    P_tr = add_polynomial_features(X_tr[:small], degree)
    P_te = add_polynomial_features(X_te, degree)
    P_tr, P_te = standardize(P_tr, P_te)
    print(f"\nStep 8: degree {degree}, different lam values")
    print("    lam    train RMSE    test RMSE")
    for lam in [0.0, 0.01, 0.1, 1.0]:
        w8, b8, _ = train(P_tr, y_tr[:small], lr=0.01, epochs=20000, lam=lam)
        print(f"  {lam:5.2f}  {rmse_dollars(P_tr, y_tr[:small], w8, b8):11,.0f}  "
              f"{rmse_dollars(P_te, y_te, w8, b8):11,.0f}")
    print("\nIf you added lam to mse() and gradients(), test error should improve"
          " for some lam > 0. If all rows look the same, Step 8 isn't done yet.")


if __name__ == "__main__":
    main()
