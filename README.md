
The following README was generated using Claude to help me understand what steps I need to take to create a working system. Then end contains 5 things I learned doing this excusize. 

# Project 1: Linear regression from scratch

**Goal:** predict a house's sale price from a few features, using gradient
descent that *you* write in NumPy. This is the exact training loop a neural
network uses, just with one layer and no activation function. Every later
project reuses it.

You write the core code. The starter files give you structure, hints, and
checks that tell you if you got it right. Look for `# TODO` markers.

---

## Setup (once)

Open a terminal in the `neural_network` folder and activate your venv:

```
.venv\Scripts\activate
pip install pandas scikit-learn
```

## Step 0: Warm‑up on fake data  →  `step0_gradient_descent.py`

Before real data, train on data where you *know* the answer. The script
makes points along `y = 3x + 7` plus noise. If your gradient descent is right,
it will find `w ≈ 3` and `b ≈ 7`.
`
The idea in four lines:
1. **Predict:** `y_hat = w * x + b`
2. **Loss (MSE):** `L = mean((y_hat - y)**2)`. One number for "how wrong are we".
3. **Gradient:** how `L` changes if we nudge `w` or `b`:
   `dL/dw = 2 * mean((y_hat - y) * x)` and `dL/db = 2 * mean(y_hat - y)`
   (chain rule: derivative of the square, times derivative of `y_hat`)
4. **Update:** step downhill: `w -= lr * dL/dw`, `b -= lr * dL/db`. Repeat.

Run: `python 01_linear_regression\step0_gradient_descent.py`

✅ Done when it prints `w` near 3, `b` near 7, and the loss plot goes down.
Then try `lr = 0.0001` (too slow) and `lr = 1.5` (explodes). Seeing both
is the point.

## Step 1: Get the data

1. Make a free Kaggle account.
2. Go to the **House Prices - Advanced Regression Techniques** competition,
   accept the rules, open the Data tab, and download `train.csv`.
3. Put it at `01_linear_regression\data\train.csv`.

Only use `train.csv`. Kaggle's `test.csv` has no prices, so we make our own
test set out of `train.csv`.

Do the Python course (`00_python_course`) through Lesson 8 first.

## Steps 2–8  →  `linreg_house_prices.py`

The file is split into functions, one per step. Do them in order and run the
script after each one; it skips parts whose TODO isn't done yet.

| Step | What you write | Concept |
|---|---|---|
| 2 | `train_test_split` | Never grade yourself on data you trained on |
| 3 | `standardize` | Features on different scales make gradient descent zig‑zag |
| 4 | `predict`, `mse`, `gradients`, `train` | Same as Step 0, but with a weight **vector** and `X @ w` |
| 5 | (plot is given) | Loss curve, learning rate |
| 6 | (given) compare with sklearn and the normal equation | Gradient descent should land on the same answer as the exact formula from Lecture 1 |
| 7 | `add_polynomial_features` | Overfitting: train error ↓, test error ↑ |
| 8 | add `lam` to `mse` and `gradients` | L2 regularization pulls weights toward 0 |

### Shape cheat sheet (most bugs are shape bugs)
- `X`: `(n_samples, n_features)`, e.g. `(1168, 5)`
- `w`: `(n_features,)`
- `b`: a single float
- `X @ w + b`: `(n_samples,)` → same shape as `y`
- gradient of `w`: `(2 / n) * X.T @ (y_hat - y)` → `(n_features,)`

If you're stuck, `print(something.shape)` is your best friend.

### Steps 7–8 in plain words
- **Overfitting:** give the model more freedom (squares, cubes, products of
  features) and it starts memorizing training houses. Train error keeps
  falling, test error goes up.
- **Regularization:** add `lam * sum(w**2)` to the loss. Big weights now cost
  something, so the model stays simpler. Its gradient adds `2 * lam * w`.
  Don't regularize `b`.

---![alt text](image.png)

## What I learned (fill this in when you're done)
1. position of : either at the front or back determins where you take the data from, and also changes the size of the amount you grab, with : at the front taking the amount specified with : at the end taking the rest
2. If you increase the number of weights you have and also have the new weights non-linear, you can more closley model how a real world house price works rather than a linear one that does not make since for most cases.
3. The Bias you add is essentialy the the shift you make when you are standardizing your data to 1 with mean 0. I belive in this case it was the average house price being 180,390
4. A smaller lr shifts your line less meaning you will need more trials in order to get it to the correct position. If the lr is to high however it causes the line to move to much and we will never be able to get a precise enough answer. We need something inbetween for the number of lr and the number of trials in order to get an accurate enough reading in a quick enough time.
5. The first few hundred trials moves the line really fast towards the correct line, and then it barely moves after that. So if you train past a point, the data will not improve like it did as much near the start.
