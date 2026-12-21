from pathlib import Path
import time
import torch


def benchmark_matmul(device: torch.device, size: int = 2048, runs: int = 10, warmup: int = 3) -> float:
    a = torch.randn((size, size), device=device, dtype=torch.float32)
    b = torch.randn((size, size), device=device, dtype=torch.float32)

    for _ in range(warmup):
        _ = a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(runs):
        _ = a @ b
    if device.type == "cuda":
        torch.cuda.synchronize()
    end = time.perf_counter()

    return (end - start) / runs


def run_bonus(output_path: Path | None = None, size: int = 2048, runs: int = 10) -> str:
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    torch.manual_seed(42)

    log("=== Bonus Challenge: CPU vs GPU Matrix Multiplication ===")
    log(f"Matrix dimensions: ({size}x{size}) @ ({size}x{size}) -> ({size}x{size}), dtype=torch.float32, runs={runs}")

    cpu_device = torch.device("cpu")
    cpu_avg_sec = benchmark_matmul(cpu_device, size=size, runs=runs)
    log(f"CPU average time: {cpu_avg_sec * 1000:.2f} ms")

    if torch.cuda.is_available():
        gpu_device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(gpu_device)
        gpu_avg_sec = benchmark_matmul(gpu_device, size=size, runs=runs)
        speedup = cpu_avg_sec / gpu_avg_sec if gpu_avg_sec > 0 else float("inf")

        log(f"GPU device: {gpu_name}")
        log(f"GPU average time: {gpu_avg_sec * 1000:.2f} ms")
        log(f"Speedup (GPU vs CPU): {speedup:.2f}x faster on GPU")
    else:
        log("GPU available: False (torch.cuda.is_available() is False)")
        log("GPU average time: N/A (running on CPU; enable a GPU runtime in Colab or use a CUDA GPU to compare)")

    report = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

    return report


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "bonus_cpu_vs_gpu_matmul_output.txt"
    run_bonus(default_out)