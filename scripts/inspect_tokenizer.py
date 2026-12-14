
from transformers import AutoTokenizer, AutoModel

tokenizer = AutoTokenizer.from_pretrained("./tokenizer")
encoder = AutoModel.from_pretrained("./encoder")

print("========== TOKENIZER DETAILS ==========")

print("Vocabulary size:", tokenizer.vocab_size)
print("Total tokenizer length:", len(tokenizer))
print("Added vocabulary:", tokenizer.get_added_vocab())
print("Special tokens:", tokenizer.special_tokens_map)
print("Special token IDs:", tokenizer.all_special_ids)

print("\n========== ENCODER DETAILS ==========")

print("Config vocabulary size:", encoder.config.vocab_size)
print("Embedding rows:",
      encoder.embeddings.word_embeddings.weight.shape[0])

print("\n========== TOKEN ID CHECK ==========")

all_ids = list(tokenizer.get_vocab().values())

print("Maximum tokenizer token ID:", max(all_ids))
print("Minimum tokenizer token ID:", min(all_ids))

print("\n========== COMPLETE ==========")
