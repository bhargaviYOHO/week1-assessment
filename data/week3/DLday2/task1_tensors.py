from pathlib import Path
import numpy as np
import torch


def run_task1(output_path: Path | None = None) -> str:
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Create tensors with required constructors and print shape, dtype, and device
    t_tensor = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t_zeros = torch.zeros((2, 3))
    t_ones = torch.ones((2, 3))
    t_arange = torch.arange(0, 12, 1)
    t_randn = torch.randn((3, 4))

    log("=== 1. Tensor Creation (shape, dtype, device) ===")
    for name, tensor in [
        ("torch.tensor", t_tensor),
        ("torch.zeros", t_zeros),
        ("torch.ones", t_ones),
        ("torch.arange", t_arange),
        ("torch.randn", t_randn),
    ]:
        log(
            f"{name:14s} -> shape={tuple(tensor.shape)}, "
            f"dtype={tensor.dtype}, device={tensor.device}"
        )

    # 2. Slice rows and columns, reshape with .view() and .reshape(), and transpose
    log("\n=== 2. Slicing, Reshaping & Transpose ===")
    grid = torch.arange(1, 13).reshape(3, 4)
    row_slice = grid[0:2, :]
    col_slice = grid[:, 1:3]
    sub_cell = grid[1, 2]

    viewed = grid.view(2, 6)
    reshaped = grid.reshape(4, 3)
    transposed = grid.T  # equivalent to grid.transpose(0, 1)

    log(f"Original (3x4):\n{grid}")
    log(f"Rows 0..1, all cols:\n{row_slice}")
    log(f"All rows, cols 1..2:\n{col_slice}")
    log(f"Element [1, 2]: {sub_cell.item()}")
    log(f".view(2, 6) shape: {tuple(viewed.shape)}")
    log(f".reshape(4, 3) shape: {tuple(reshaped.shape)}")
    log(f"Transposed (.T) shape: {tuple(transposed.shape)}")

    # 3. Matrix multiplication with @ and torch.matmul for (3x4) and (4x2) -> (3x2)
    log("\n=== 3. Matrix Multiplication ((3x4) @ (4x2)) ===")
    a = torch.randn(3, 4)
    b = torch.randn(4, 2)

    out_at = a @ b
    out_matmul = torch.matmul(a, b)

    assert out_at.shape == torch.Size([3, 2])
    assert torch.allclose(out_at, out_matmul)

    log(f"(3x4) @ (4x2) -> {out_at.shape}")
    log(f"torch.matmul((3x4), (4x2)) -> {out_matmul.shape}")

    # 4. Convert between NumPy and PyTorch tensors
    log("\n=== 4. NumPy <-> PyTorch Interop ===")
    np_array = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int64)
    from_np = torch.from_numpy(np_array)
    back_to_np = from_np.numpy()

    log(f"np.ndarray -> torch.Tensor: type={type(from_np)}, shape={tuple(from_np.shape)}, dtype={from_np.dtype}")
    log(f"torch.Tensor -> np.ndarray: type={type(back_to_np)}, shape={back_to_np.shape}, dtype={back_to_np.dtype}")

    # 5. Move tensor to GPU if available, otherwise confirm CPU
    log("\n=== 5. Device Placement ===")
    cuda_available = torch.cuda.is_available()
    device = torch.device("cuda" if cuda_available else "cpu")
    moved_tensor = a.to(device)

    log(f"torch.cuda.is_available(): {cuda_available}")
    log(f"Device: {moved_tensor.device}")

    report = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

    return report


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "task1_tensors_output.txt"
    run_task1(default_out)