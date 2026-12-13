
import torch

checkpoint = torch.load(
    "lynx_transformer.pth",
    map_location="cpu",
    weights_only=True
)

print("========== CHECKPOINT METADATA ==========")

print("Checkpoint object:", type(checkpoint))
print("Number of tensors:", len(checkpoint))

print("\n========== CLASSIFIER LAYER INDICES ==========")

for key, value in checkpoint.items():
    if key.startswith("classifier."):
        print(key, tuple(value.shape))

print("\n========== NON-ENCODER PARAMETERS ==========")

for key, value in checkpoint.items():
    if not key.startswith("encoder."):
        print(key, tuple(value.shape))

print("\n========== CHECKPOINT COMPLETE ==========")
