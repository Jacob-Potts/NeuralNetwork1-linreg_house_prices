"""
Step 0: gradient descent on fake data where we know the right answer.

True relationship: y = 3x + 7 (+ noise).
Your job: fill in the TODOs so the loop finds w ≈ 3 and b ≈ 7.
"""
import numpy as np
import matplotlib.pyplot as plt

# ---- Make fake data (given) ----
rng = np.random.default_rng(seed=0)    # seed = same "random" numbers every run
x = rng.uniform(0, 10, size=100)       # 100 x values between 0 and 10, shape (100,)
y = 3 * x + 7 + rng.normal(0, 2, size=100)

# ---- Settings you can play with ----
lr = 0.01          # learning rate: how big each downhill step is
epochs = 2000     # how many times we update w and b

# ---- Start from a bad guess ----
w = 0.0
b = 0.0
loss_history = []

for epoch in range(epochs):
    #  1: prediction for every x at once (no loop needed, NumPy does it element-wise)
    y_hat = w * x + b

    #  2: mean squared error. Hint: np.mean(...)
    loss = np.mean((y_hat - y) ** 2)

    #  3: gradients (see README for the formulas)
    dw = 2 * np.mean((y_hat - y) * x)
    db = 2 * np.mean(y_hat - y)

    #  4: update w and b by stepping *against* the gradient
    w -= lr * dw
    b -= lr * db

    if loss is None or dw is None:
        raise SystemExit("Fill in TODOs 1-4 first, then run again.")

    loss_history.append(loss)
    if epoch % 200 == 0:
        print(f"epoch {epoch:4d}  loss {loss:10.4f}  w {w:.4f}  b {b:.4f}")

print(f"\nFinal: w = {w:.3f} (true 3), b = {b:.3f} (true 7)")

# ---- Check yourself against NumPy's exact answer ----
true_w, true_b = np.polyfit(x, y, deg=1)
print(f"Exact least-squares answer: w = {true_w:.3f}, b = {true_b:.3f}")

# ---- Plots (given) ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(loss_history)
ax1.set_xlabel("epoch"); ax1.set_ylabel("MSE loss"); ax1.set_yscale("log")
ax1.set_title("Loss should go down")
ax2.scatter(x, y, s=10, label="data")
xs = np.linspace(0, 10, 50)
ax2.plot(xs, w * xs + b, color="red", label="your line")
ax2.legend(); ax2.set_title("Fit")
plt.tight_layout()
plt.show()
