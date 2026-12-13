
import torch

checkpoint = torch.load(
    "lynx_transformer.pth",
    map_location="cpu",
    weights_only=True
)

print("\n========== CHECKPOINT ARCHITECTURE ==========")

print("\nTOTAL PARAMETERS:", len(checkpoint))

print("\nALL PARAMETER NAMES AND SHAPES:")

for name, tensor in checkpoint.items():
    if isinstance(tensor, torch.Tensor):
        print(f"{name:75} {tuple(tensor.shape)}")
    else:
        print(name, type(tensor).__name__)

print("\n========== CLASSIFIER-RELATED PARAMETERS ==========")

for name, tensor in checkpoint.items():
    if any(word in name.lower() for word in [
        "classifier", "head", "pooler", "linear", "projection"
    ]):
        print(name, tuple(tensor.shape))

print("\n========== EMBEDDING DIMENSIONS ==========")

for name, tensor in checkpoint.items():
    if "word_embeddings.weight" in name:
        print(name, tuple(tensor.shape))
