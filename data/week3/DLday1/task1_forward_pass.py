from pathlib import Path
import numpy as np

# Reproducibility kosam random seed set chesthunnam
np.random.seed(1)

# Layer dimensions
INPUT_DIM = 3
HIDDEN_DIM = 4
OUTPUT_DIM = 1

# Weights (np.random.randn) & Biases (np.zeros) initialisation
W1 = np.random.randn(INPUT_DIM, HIDDEN_DIM)   # Shape: (3, 4) -> 3x4
b1 = np.zeros(HIDDEN_DIM)                     # Shape: (4,)   -> 4

W2 = np.random.randn(HIDDEN_DIM, OUTPUT_DIM)  # Shape: (4, 1) -> 4x1
b2 = np.zeros(OUTPUT_DIM)                     # Shape: (1,)   -> 1


def relu(x):
    """ReLU activation: max(0, x)."""
    return np.maximum(0.0, x)


def sigmoid(x):
    """Sigmoid activation: 1 / (1 + exp(-x))."""
    return 1.0 / (1.0 + np.exp(-x))


def forward(x):
    """
    Forward pass using matrix multiplication:
    Input (3) -> Hidden Layer (4, ReLU) -> Output Layer (1, Sigmoid)
    """
    x = np.asarray(x, dtype=np.float64)

    # Hidden layer
    z1 = x @ W1 + b1        # (3,) @ (3, 4) + (4,) -> (4,)
    a1 = relu(z1)           # Hidden activations -> (4,)

    # Output layer
    z2 = a1 @ W2 + b2       # (4,) @ (4, 1) + (1,) -> (1,)
    y_hat = sigmoid(z2)     # Output probability -> (1,)

    return z1, a1, z2, y_hat


def get_diagram(x_val, h_val, prob_val):
    """Returns network diagram with parameter and tensor shapes."""
    h_str = ", ".join(f"{v:.4f}" for v in h_val)
    p_str = f"{prob_val[0]:.4f}"
    return f"""
==================== SUBMISSION DIAGRAM ====================

  Input Layer (3)        Hidden Layer (4, ReLU)       Output Layer (1, Sigmoid)

   x0 = {x_val[0]:5.1f}  --\\
                       +-->  h0  (ReLU)  --\\
   x1 = {x_val[1]:5.1f}  --+-->  h1  (ReLU)  ---+-->  y_hat (Sigmoid) = {p_str}
                       +-->  h2  (ReLU)  --/
   x2 = {x_val[2]:5.1f}  --/    \\->  h3  (ReLU)  -/

  Hidden values (a1): [{h_str}]

  Shapes Summary:
  • Input x  : shape {x_val.shape}   (3 features)
  • W1       : {W1.shape[0]}x{W1.shape[1]} (shape {W1.shape}) -> weights from 3 inputs to 4 hidden neurons
  • b1       : {b1.shape[0]}   (shape {b1.shape})   -> bias for each of the 4 hidden neurons
  • a1       : shape {a1.shape}   (4 hidden outputs after ReLU)
  • W2       : {W2.shape[0]}x{W2.shape[1]} (shape {W2.shape}) -> weights from 4 hidden neurons to 1 output neuron
  • b2       : {b2.shape[0]}   (shape {b2.shape})   -> bias for the 1 output neuron
  • y_hat    : shape {prob_val.shape}   (output probability in [0, 1])

============================================================
""".strip("\n")


def build_submission_text(x_input, z1, a1, z2, y_hat):
    """Builds complete submission output string."""
    lines = [
        "==================== SUBMISSION: TASK 1 ====================",
        "",
        "--- 1. Printed Shapes ---",
        f"W1: {W1.shape[0]}x{W1.shape[1]}",
        f"b1: {b1.shape[0]}",
        f"W2: {W2.shape[0]}x{W2.shape[1]}",
        f"b2: {b2.shape[0]}",
        "",
        "--- 2. Forward Pass Outputs ---",
        f"Input x                       : {x_input}",
        f"Hidden pre-activation (z1)    : {z1}",
        f"Hidden values (ReLU output a1): {a1}",
        f"Output pre-activation (z2)    : {z2}",
        f"Output probability (Sigmoid)  : {y_hat}",
        "",
        "--- 3. Diagram ---",
        get_diagram(x_input, a1, y_hat),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    x_input = np.array([0.5, -1.2, 3.0])
    z1, a1, z2, y_hat = forward(x_input)

    submission_output = build_submission_text(x_input, z1, a1, z2, y_hat)
    print(submission_output)

    # Save output to task1_Forward_pass_output.txt in the same folder
    output_path = Path(__file__).resolve().parent / "task1_Forward_pass_output.txt"
    output_path.write_text(submission_output + "\n", encoding="utf-8")
    print(f"\nSaved output file to: {output_path}")