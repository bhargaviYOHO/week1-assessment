from pathlib import Path
import torch

ckpt_path = Path(__file__).resolve().parent / "best_breast_cancer_mlp.pt"
ckpt = torch.load(ckpt_path, map_location="cpu")

print("Checkpoint keys:", list(ckpt.keys()))
print("Best Epoch:", ckpt.get("epoch"))
print("Best Val Loss:", round(ckpt.get("val_loss", 0.0), 4))
print("Best Val Acc:", round(ckpt.get("val_acc", 0.0), 4))

print("\nSaved weight tensor shapes:")
for layer_name, tensor in ckpt["model_state_dict"].items():
    print(f"  {layer_name:22s} -> shape={tuple(tensor.shape)}, dtype={tensor.dtype}")