
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, AutoModel

BASE_DIR = Path(__file__).resolve().parent
ENCODER_DIR = BASE_DIR / "encoder"
TOKENIZER_DIR = BASE_DIR / "tokenizer"
CHECKPOINT = BASE_DIR / "lynx_transformer.pth"

print("\n========== LYNX MODEL INSPECTION ==========\n")

# 1. Inspect configuration
with open(BASE_DIR / "config.json", encoding="utf-8") as f:
    lynx_config = json.load(f)

print("LYNX CONFIG:")
print(json.dumps(lynx_config, indent=2))

# 2. Load tokenizer
print("\nLOADING TOKENIZER...")
tokenizer = AutoTokenizer.from_pretrained(
    str(TOKENIZER_DIR),
    local_files_only=True
)
print("Tokenizer:", type(tokenizer).__name__)
print("Vocabulary size:", tokenizer.vocab_size)

# 3. Load encoder configuration
print("\nLOADING ENCODER CONFIG...")
encoder_config = AutoConfig.from_pretrained(
    str(ENCODER_DIR),
    local_files_only=True
)
print("Architecture:", encoder_config.architectures)
print("Hidden size:", encoder_config.hidden_size)
print("Number of layers:", encoder_config.num_hidden_layers)

# 4. Load encoder
print("\nLOADING ENCODER...")
encoder = AutoModel.from_pretrained(
    str(ENCODER_DIR),
    local_files_only=True
)
print("Encoder loaded:", type(encoder).__name__)

# 5. Test tokenization and encoder inference
question = "What is 25 multiplied by 4?"

inputs = tokenizer(
    question,
    return_tensors="pt",
    truncation=True,
    max_length=lynx_config["max_length"],
    padding="max_length"
)

with torch.no_grad():
    outputs = encoder(**inputs)

print("\nENCODER TEST:")
print("Input shape:", inputs["input_ids"].shape)
print("Output shape:", outputs.last_hidden_state.shape)

# 6. Inspect classifier checkpoint safely
print("\nINSPECTING LYNX CHECKPOINT...")

checkpoint = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

print("Checkpoint type:", type(checkpoint).__name__)

if isinstance(checkpoint, dict):
    print("Number of parameter entries:", len(checkpoint))

    for name, tensor in list(checkpoint.items())[:15]:
        if isinstance(tensor, torch.Tensor):
            print(f"{name}: {tuple(tensor.shape)}")
        else:
            print(f"{name}: {type(tensor).__name__}")

print("\n========== INSPECTION COMPLETE ==========\n")
