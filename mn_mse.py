import numpy as np

x = np.array([1,2,3], dtype = float)
y = np.array([7,8,9], dtype = float)


X1 = np.array([[1],[2],[3]])
y1 = np.array([7,8,9])

X2 = np.array([[1,10],[2,20],[3,30]])
y2 = np.array([7,8,9])


X3 = np.array([[1,10],[2,20],[3,30]])
y3 = np.array([[7,77],[8,88],[9,99]]) 


def predict(x, w, b):
    return x @ w + b

def MSE(y_true, y_pred):
    return np.mean((y_pred - y_true)**2)

def compute_gradients(x, y, w, b):
    y_pred = predict(x, w, b)
    errors = y_pred - y

    d_w = (2 / x.shape[0]) * (x.T @ errors)

    d_b = 2 * np.mean(errors, axis=0)

    return d_w, d_b

def train_linear_regression(x, y, lr=0.01, n_steps=2000):

    if y.ndim == 1:
        y = y.reshape(-1, 1)

    # === НОРМАЛИЗАЦИЯ ===
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x = (x - x_mean) / x_std

    n_samples, n_features = x.shape
    n_outputs = y.shape[1]

    w = np.zeros((n_features, n_outputs))
    b = np.zeros(n_outputs)

    for step in range(n_steps):
        y_pred = predict(x, w, b)
        errors = y_pred - y

        d_w = (2 / n_samples) * (x.T @ errors)
        d_b = 2 * errors.mean(axis=0)

        w -= lr * d_w
        b -= lr * d_b

        if step % 200 == 0:
            print(f"Step {step}, MSE={MSE(y,y_pred):.4f}")

    return w, b

w2, b2 = train_linear_regression(X2, y2, n_steps=500)
print("=============================================")
w3, b3 = train_linear_regression(X3, y3, n_steps=500)
