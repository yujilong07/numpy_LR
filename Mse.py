import numpy as np

x = np.array([1,2,3], dtype = float)
y = np.array([7,8,9], dtype = float)

w = 0.0
b = 0.0

def predict(x, w, b):
    y_pred = np.zeros_like(x, dtype=float)  # vector the same size of x_i
    for i in range(len(x)):
        y_pred[i] = w * x[i] + b
    return y_pred

# OR
# def predict(x, w, b):
    # return w * x + b
# w = 0.0
# b = 0.0
# y_pred = predict(x, w, b)


def MSE (y_true, y_pred):
	return np.mean((y_pred-y_true) ** 2)


def compute_gradients(x, y, w, b):
    y_pred = predict(x,w,b)
    errors = y_pred - y
    d_w = 2 * np.mean(errors * x)
    d_b = 2 * np.mean(errors)
    return d_w, d_b

lr = 0.1  # learning rate

y_pred = predict(x, w, b)
print("MSE before:", MSE(y, y_pred))
for epoch in range(0,1000):
    d_w, d_b = compute_gradients(x, y, w, b)

    w = w - lr * d_w
    b = b - lr * d_b

    y_pred_new = predict(x, w, b)
    print("w, b after step:", w, b)
    print("MSE after:", MSE(y, y_pred_new))