import matplotlib.pyplot as plt
import numpy as np
import torch


def relu(x):
    x = np.asarray(x, dtype=np.float64)
    return np.maximum(0.0, x)


def relu_deriv(x):
    return (np.asarray(x, dtype=np.float64) > 0.0).astype(np.float64)


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    x = np.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    x = np.asarray(x, dtype=np.float64)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def mse(y_pred, y_true):
    y_pred = np.asarray(y_pred, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    return float(np.mean((y_pred - y_true) ** 2))


def cross_entropy(y_pred, y_true, eps=1e-12):
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), eps, 1.0 - eps)
    y_true = np.asarray(y_true, dtype=np.float64)
    return float(-np.mean(y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred)))


def train_xor_numpy(epochs=5000, lr=0.5, seed=42):
    rng = np.random.default_rng(seed)
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    y = np.array([[0.0], [1.0], [1.0], [0.0]], dtype=np.float64)

    # 2-4-1 network: He init for ReLU hidden, Xavier/normal for output
    W1 = rng.normal(0.0, np.sqrt(2.0 / 2.0), size=(2, 4))
    b1 = np.zeros((1, 4), dtype=np.float64)
    W2 = rng.normal(0.0, np.sqrt(1.0 / 4.0), size=(4, 1))
    b2 = np.zeros((1, 1), dtype=np.float64)

    losses = []
    eps = 1e-7
    n = X.shape[0]

    for _ in range(epochs):
        # Forward pass
        z1 = X @ W1 + b1
        a1 = relu(z1)
        z2 = a1 @ W2 + b2
        y_hat = np.clip(sigmoid(z2), eps, 1.0 - eps)

        loss = -np.mean(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat))
        losses.append(float(loss) if np.isfinite(loss) else 1e6)

        # Backward pass (BCE + Sigmoid => dL/dz2 = (y_hat - y) / n)
        dz2 = (y_hat - y) / n
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        da1 = dz2 @ W2.T
        dz1 = da1 * relu_deriv(z1)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent update
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if not (np.all(np.isfinite(W1)) and np.all(np.isfinite(W2))):
            losses.extend([1e6] * (epochs - len(losses)))
            break

    z1 = X @ W1 + b1
    a1 = relu(z1)
    preds = sigmoid(a1 @ W2 + b2).reshape(-1)
    return preds, losses


def verify_autograd():
    # Hand calculation:
    # L = (w*x + b - t)^2
    # dL/dw = 2*(w*x + b - t)*x = 2*(1*2 + 0 - 10)*2 = 2*(-8)*2 = -32.0
    # dL/db = 2*(w*x + b - t)*1 = 2*(-8)*1 = -16.0
    w = torch.tensor(1.0, requires_grad=True)
    x = torch.tensor(2.0)
    b = torch.tensor(0.0, requires_grad=True)
    t = torch.tensor(10.0)
    loss = (w * x + b - t) ** 2
    loss.backward()
    print(f"Autograd: w.grad = {w.grad.item():.1f}, b.grad = {b.grad.item():.1f}")


EXPLANATIONS = {
    "Dropout": (
        "Randomly zeroes a fraction of activations during training so neurons cannot co-adapt. "
        "Acts as regularisation and is turned off during evaluation."
    ),
    "BatchNorm": (
        "Normalises layer activations across each mini-batch and applies learnable scale and shift. "
        "Stabilises gradients and speeds up convergence."
    ),
    "Early Stopping": (
        "Tracks validation loss or metric each epoch and stops once improvement stalls. "
        "Prevents overfitting and keeps the best checkpoint."
    ),
}


def main():
    sm = softmax([2.0, 1.0, 0.1])
    print("softmax([2.0, 1.0, 0.1]) =", np.round(sm, 3))
    print("MSE test:", round(mse([0.2, 0.8], [0.0, 1.0]), 4))
    print("BCE test:", round(cross_entropy([0.2, 0.8], [0.0, 1.0]), 4))

    verify_autograd()

    preds_05, losses_05 = train_xor_numpy(epochs=5000, lr=0.5)
    print("XOR predictions after training:", np.round(preds_05, 2))

    _, losses_001 = train_xor_numpy(epochs=5000, lr=0.01)
    _, losses_5 = train_xor_numpy(epochs=5000, lr=5.0)
    print(
        f"Final losses -> lr=0.01: {losses_001[-1]:.4f}, "
        f"lr=0.5: {losses_05[-1]:.4f}, lr=5.0: {losses_5[-1]:.4f}"
    )

    plt.figure(figsize=(8, 4.5))
    plt.plot(np.clip(losses_001, 0, 5), label="lr=0.01 (slow)")
    plt.plot(np.clip(losses_05, 0, 5), label="lr=0.5 (converges)")
    plt.plot(np.clip(losses_5, 0, 5), label="lr=5.0 (diverges/oscillates)")
    plt.title("XOR Loss Curves Across Learning Rates")
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss (clipped at 5)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("xor_loss_curves.png", dpi=150)
    plt.close()

    for name, text in EXPLANATIONS.items():
        print(f"{name}: {text}")


if __name__ == "__main__":
    main()