# Linear Regression from Scratch: House Prices

Predicting house sale prices with linear regression and gradient descent, using
NumPy for the math. scikit-learn is only used to check the answer.

This is a learning project. It uses the same training loop as a neural network
(predict, measure the loss, compute gradients, update the weights), but with a
single layer and no activation function.

## Results

The model uses five features from Kaggle's House Prices dataset, with 1,168
houses for training and 292 for testing.

| | RMSE |
|---|---|
| Train | $38,302 |
| Test | $38,324 |

The features are standardized, so each weight is the change in predicted price
when that feature goes up by one standard deviation:

| Feature | Weight |
|---|---|
| `OverallQual` | $29,355 |
| `GrLivArea` | $24,991 |
| `TotalBsmtSF` | $11,909 |
| `GarageCars` | $11,250 |
| `YearBuilt` | $9,160 |
| Bias | $180,390 |

These match both scikit-learn's `LinearRegression` and the normal equation to
the precision printed.

![Training loss dropping steeply, then flattening out](image.png)

### Overfitting

Adding powers of each feature lets the model fit curves. Training on only 60
houses makes the overfitting easy to see:

| Degree | Train RMSE | Test RMSE |
|---|---|---|
| 1 | $19,613 | $44,724 |
| 2 | $19,106 | $39,659 |
| 3 | $18,729 | $49,542 |
| 5 | $18,439 | $127,034 |
| 8 | $18,366 | $54,297 |

Train error keeps falling, while test error is lowest at degree 2.

### Ridge regularization

Adding `lam * sum(w**2)` to the loss penalizes large weights. On the degree 8
model, still with 60 training houses:

| `lam` | Train RMSE | Test RMSE |
|---|---|---|
| 0 | $18,573 | $279,170 |
| 0.01 | $18,746 | $221,365 |
| 0.1 | $18,970 | $107,574 |
| 1 | $19,949 | $32,928 |

Two notes on these numbers:

- The `lam = 0` row differs from degree 8 in the table above because it uses a
  smaller learning rate (0.01 instead of 0.05), and neither run had fully
  converged after 20,000 epochs.
- The `lam` values are compared directly on the test set. A fairer way to choose
  one would be a validation set or cross-validation.

## How it works

Each training step does four things:

```python
y_hat = X @ w + b                      # predict
loss  = np.mean((y_hat - y) ** 2)      # measure the error

dw = (2 / n) * X.T @ (y_hat - y)       # compute gradients
db = (2 / n) * np.sum(y_hat - y)

w = w - lr * dw                        # step downhill
b = b - lr * db
```

## Run it

1. Clone the repo and install the packages:

   ```
   pip install numpy pandas matplotlib scikit-learn
   ```

2. Download `train.csv` from Kaggle's
   [House Prices competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data)
   and put it at `data/train.csv`.

3. Run either script from the repo folder:

   ```
   python step0_gradient_descent.py
   python linreg_house_prices.py
   ```

Close the plot window to let `linreg_house_prices.py` continue.

## Files

| File | Contents |
|---|---|
| `step0_gradient_descent.py` | Warm-up: recovers a known line (`y = 3x + 7`) from noisy data |
| `linreg_house_prices.py` | The full project, from loading the data to ridge regularization |

## What I learned

1. **Slicing splits the data.** The position of the `:` decides which part you
   take. `idx[:n]` takes the first `n` items, and `idx[n:]` takes the rest.
2. **Curves can fit better than straight lines.** Adding non-linear features,
   each with its own weight, can model real house prices more closely than a
   purely linear model.
3. **The bias is the baseline price.** Because the features are standardized to
   mean 0, the bias is the average house price in the training set, $180,390.
4. **The learning rate is a trade-off.** If it is too small, training needs many
   more steps. If it is too large, the updates overshoot and never settle on a
   good answer.
5. **Most of the progress happens early.** The loss drops quickly at first and
   then barely changes, so training past that point adds very little.

## Credits

I built this with help from Claude, which provided the project outline,
explanations, code review, and help with this README.
