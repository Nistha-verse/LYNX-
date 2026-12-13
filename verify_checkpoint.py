
import json
import torch
from transformers import AutoTokenizer, AutoModel

print("========== LYNX CHECKPOINT VALIDATION ==========")

# 1. Load configuration
with open("config.json", "r") as f:
    config = json.load(f)

# 2. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("./tokenizer")

print("\nTOKENIZER")
print("Class:", tokenizer.__class__.__name__)
print("Reported vocabulary:", tokenizer.vocab_size)
print("Tokenizer length:", len(tokenizer))

# 3. Load encoder
encoder = AutoModel.from_pretrained("./encoder")

print("\nENCODER")
print("Class:", encoder.__class__.__name__)
print("Hidden size:", encoder.config.hidden_size)
print("Layers:", encoder.config.num_hidden_layers)
print("Embedding rows:", encoder.embeddings.word_embeddings.weight.shape[0])

# 4. Load complete checkpoint
checkpoint = torch.load(
    "lynx_transformer.pth",
    map_location="cpu",
    weights_only=True
)

print("\nCHECKPOINT")
print("Total tensors:", len(checkpoint))

# 5. Compare checkpoint encoder with standalone encoder
checkpoint_encoder = {
    key.removeprefix("encoder."): value
    for key, value in checkpoint.items()
    if key.startswith("encoder.")
}

standalone_encoder = encoder.state_dict()

print("\nENCODER WEIGHT COMPARISON")

if checkpoint_encoder.keys() != standalone_encoder.keys():
    print("Parameter key mismatch!")
    print("Checkpoint-only:", checkpoint_encoder.keys() - standalone_encoder.keys())
    print("Standalone-only:", standalone_encoder.keys() - checkpoint_encoder.keys())
else:
    mismatches = []

    for key in checkpoint_encoder:
        if not torch.equal(
            checkpoint_encoder[key],
            standalone_encoder[key]
        ):
            mismatches.append(key)

    print("Different tensors:", len(mismatches))

    if mismatches:
        print("First differences:", mismatches[:10])
    else:
        print("All encoder tensors match exactly!")

# 6. Inspect classifier architecture dimensions
print("\nCLASSIFIER PARAMETERS")

for name, tensor in checkpoint.items():
    if name.startswith("classifier."):
        print(name, tuple(tensor.shape))

# 7. Check embedding/tokenizer discrepancy
print("\nVOCABULARY CHECK")
print("Tokenizer length:", len(tokenizer))
print("Encoder embedding rows:",
      encoder.embeddings.word_embeddings.weight.shape[0])

print("\n========== VALIDATION COMPLETE ==========")
