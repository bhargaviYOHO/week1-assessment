import time
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, random_split


def resolve_csv_path() -> Path | None:
    """Look for a CSV inside DLday3 or nearby data folders; return None if not found."""
    base_dir = Path(__file__).resolve().parent
    candidates = [
        base_dir / "breast_cancer.csv",
        base_dir / "data.csv",
        base_dir.parent / "data.csv",
        base_dir.parent.parent / "data.csv",
        Path.cwd() / "data.csv",
    ]
    for p in candidates:
        if p.exists() and p.is_file():
            return p

    csv_in_dir = sorted(base_dir.glob("*.csv"))
    if csv_in_dir:
        return csv_in_dir[0]

    return None


class CsvDataset(Dataset):
    def __init__(self, csv_path: str | Path | None = None, label_col: str = "target"):
        resolved = Path(csv_path) if csv_path else resolve_csv_path()

        if resolved is not None and resolved.exists():
            df = pd.read_csv(resolved)
            drop_cols = [c for c in df.columns if c.lower() in {"id", "unnamed: 0"}]
            if drop_cols:
                df = df.drop(columns=drop_cols)

            if label_col in df.columns:
                y_series = df[label_col]
                X_df = df.drop(columns=[label_col])
            else:
                y_series = df.iloc[:, -1]
                X_df = df.iloc[:, :-1]

            if y_series.dtype == object or str(y_series.dtype) == "category":
                y_encoded = pd.factorize(y_series)[0]
            else:
                y_encoded = y_series.to_numpy()

            self.features = torch.tensor(X_df.to_numpy(dtype="float32"), dtype=torch.float32)
            self.labels = torch.tensor(y_encoded, dtype=torch.long)
        else:
            from sklearn.datasets import load_breast_cancer

            data = load_breast_cancer(as_frame=True)
            df = data.frame.copy()
            df.rename(columns={"target": label_col}, inplace=True)
            out_csv = Path(__file__).resolve().parent / "breast_cancer.csv"
            df.to_csv(out_csv, index=False)

            X_df = df.drop(columns=[label_col])
            y_encoded = df[label_col].to_numpy()
            self.features = torch.tensor(X_df.to_numpy(dtype="float32"), dtype=torch.float32)
            self.labels = torch.tensor(y_encoded, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        return self.features[idx], self.labels[idx]


def count_batches_one_epoch(loader: DataLoader) -> int:
    total_batches = 0
    for _x_batch, _y_batch in loader:
        total_batches += 1
    return total_batches


def main():
    dataset = CsvDataset(label_col="target")

    # Split into train (80%) and validation (20%) with random_split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size], generator=generator
    )

    lines = []
    for num_workers in [0, 2]:
        t0 = time.perf_counter()
        loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=True,
            num_workers=num_workers,
        )
        batch_x, _batch_y = next(iter(loader))
        batches = count_batches_one_epoch(loader)
        elapsed = time.perf_counter() - t0

        lines.append(f"num_workers={num_workers} ({elapsed:.4f}s)")
        lines.append(
            f"Dataset size: {len(dataset)} | "
            f"batch features: {batch_x.shape} | "
            f"batches: {batches}"
        )

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    lines.append(f"Train size: {len(train_dataset)} | Val size: {len(val_dataset)}")
    lines.append(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    output_text = "\n".join(lines) + "\n"
    print(output_text, end="")

    output_file = Path(__file__).resolve().parent / "task1_dataset_dataloader_output.txt"
    output_file.write_text(output_text, encoding="utf-8")


if __name__ == "__main__":
    main()