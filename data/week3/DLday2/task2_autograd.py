from pathlib import Path
import torch


def run_task2(output_path: Path | None = None) -> str:
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    # 1. Initial tensors & single backward pass check
    w = torch.tensor(1.0, requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)

    loss = (w * 2 + b - 10) ** 2
    loss.backward()

    log("=== 1. Initial Gradients (Hand Calculation Check) ===")
    log(f"w.grad = {w.grad.item()}, b.grad = {b.grad.item()}")

    # 2. Manual gradient descent loop (30 steps) with no_grad() and grad.zero_()
    w_gd = torch.tensor(1.0, requires_grad=True)
    b_gd = torch.tensor(0.0, requires_grad=True)
    lr = 0.01
    steps = 30

    log("\n=== 2. Manual Gradient Descent (30 steps, lr=0.01) ===")
    for step in range(1, steps + 1):
        loss_gd = (w_gd * 2 + b_gd - 10) ** 2
        loss_gd.backward()

        with torch.no_grad():
            w_gd -= lr * w_gd.grad
            b_gd -= lr * b_gd.grad

        w_gd.grad.zero_()
        b_gd.grad.zero_()

        if step in (1, 10, 20, 30):
            log(
                f"Step {step:2d} -> loss={loss_gd.item():.6f}, "
                f"w={w_gd.item():.4f}, b={b_gd.item():.4f}"
            )

    # 3. What happens if you forget to zero gradients
    w_bad = torch.tensor(1.0, requires_grad=True)
    b_bad = torch.tensor(0.0, requires_grad=True)

    log("\n=== 3. Forgetting grad.zero_() (Gradient Accumulation) ===")
    for step in range(1, 4):
        loss_bad = (w_bad * 2 + b_bad - 10) ** 2
        loss_bad.backward()
        log(
            f"Unzeroed Step {step} -> w.grad={w_bad.grad.item():.2f}, "
            f"b.grad={b_bad.grad.item():.2f}, loss={loss_bad.item():.4f}"
        )
        with torch.no_grad():
            w_bad -= lr * w_bad.grad
            b_bad -= lr * b_bad.grad

    # 4. Explain requires_grad and detach() in 3 lines
    sample = torch.tensor(3.0, requires_grad=True)
    detached_val = sample.detach()

    log("\n=== 4. requires_grad vs detach() ===")
    log("requires_grad=True tells PyTorch autograd to track operations on a tensor so .backward() can compute its gradients.")
    log("detach() returns a new tensor sharing the same underlying data buffer but removed from the computation graph (no gradient tracking).")
    log(f"Example: sample.requires_grad={sample.requires_grad}, detached.requires_grad={detached_val.requires_grad}")

    report = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

    return report


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "task2_autograd_output.txt"
    run_task2(default_out)