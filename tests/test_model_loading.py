
import torch
from lynx.model import LYNX

print("========== LYNX MODEL LOADING TEST ==========")

try:
    lynx = LYNX()

    print("\nModel initialized successfully.")
    print("Device:", lynx.device)

    print("\nCheckpoint loaded successfully.")
    print("Encoder parameters:",
          sum(p.numel() for p in lynx.model.encoder.parameters()))

    print("Classifier parameters:",
          sum(p.numel() for p in lynx.model.classifier.parameters()))

    print("\nModel is in evaluation mode:",
          not lynx.model.training)

    print("\n========== TEST PASSED ==========")

except Exception as error:
    print("\n========== TEST FAILED ==========")
    print(type(error).__name__, error)
