from pathlib import Path
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_features: int = 16, hidden_dim: int = 32, out_features: int = 2, dropout_p: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc2 = nn.Linear(hidden_dim, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)


def run_task1_nn_module(output_path: Path | None = None) -> str:
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    torch.manual_seed(42)

    # 1. Create MLP, print architecture, and count total parameters
    model = MLP(in_features=16, hidden_dim=32, out_features=2, dropout_p=0.2)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    log("=== 1. MLP Architecture & Parameter Count ===")
    log(str(model))
    log(f"Total parameters: {total_params}")
    log(f"Trainable parameters: {trainable_params}")

    sample_input = torch.randn(8, 16)
    mlp_out = model(sample_input)
    log(f"Sample MLP input shape: {tuple(sample_input.shape)} -> output shape: {tuple(mlp_out.shape)}")

    # 2. nn.Embedding(10, 4) on a tensor of indices
    log("\n=== 2. nn.Embedding(10, 4) ===")
    embedding = nn.Embedding(num_embeddings=10, embedding_dim=4)
    indices = torch.tensor([[1, 4, 7, 2], [0, 9, 3, 5]], dtype=torch.long)
    embedded = embedding(indices)

    log(f"Indices tensor shape: {tuple(indices.shape)}, dtype: {indices.dtype}")
    log(f"Embedded output shape: {tuple(embedded.shape)}")

    # 3. nn.BatchNorm1d on a batch of shape (8, 16)
    log("\n=== 3. nn.BatchNorm1d on (8, 16) ===")
    batch = torch.randn(8, 16) * 5.0 + 3.0  # non-zero mean, non-unit std before norm
    bn = nn.BatchNorm1d(num_features=16)
    bn.train()
    normed_batch = bn(batch)

    mean_per_feature = normed_batch.mean(dim=0)
    std_per_feature = normed_batch.std(dim=0, unbiased=False)

    log(f"Normalized batch shape: {tuple(normed_batch.shape)}")
    log("Mean per feature (across 8 samples):")
    log(str(mean_per_feature.detach().numpy().round(4)))
    log("Std per feature (across 8 samples):")
    log(str(std_per_feature.detach().numpy().round(4)))

    # 4. Explain model.train() vs model.eval()
    log("\n=== 4. model.train() vs model.eval() ===")
    log("model.train() sets training mode: Dropout randomly zeros activations, and BatchNorm1d normalizes using current batch stats while updating running mean/var.")
    log("model.eval() sets evaluation mode: Dropout is disabled (passes all activations through), and BatchNorm1d uses stored running mean/var for consistent inference.")
    log("Note: Neither model.train() nor model.eval() turns off autograd on its own—use torch.no_grad() during inference to skip gradient tracking.")

    report = "\n".join(lines) + "\n"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(report, encoding="utf-8")

    return report


if __name__ == "__main__":
    default_out = Path(__file__).resolve().parent / "task1_nn_module_output.txt"
    run_task1_nn_module(default_out)