from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
import torch

# 1. Load a different text dataset
dataset = load_dataset("imdb", split="train")
print(f"Number of reviews in dataset: {len(dataset)}")
print(dataset[0]["text"][:200])   # preview first review

# 2. Initialize tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# 3. Tokenize dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=False)

tokenized_ds = dataset.map(tokenize_function, batched=True, remove_columns=["text", "label"])

# 4. Group texts into fixed-length blocks
block_size = 128

def group_texts(examples):
    concatenated_input_ids = sum(examples["input_ids"], [])
    concatenated_attention_mask = sum(examples["attention_mask"], [])

    total_length = (len(concatenated_input_ids) // block_size) * block_size

    concatenated_input_ids = concatenated_input_ids[:total_length]
    concatenated_attention_mask = concatenated_attention_mask[:total_length]

    result = {
        "input_ids": [
            concatenated_input_ids[i:i + block_size]
            for i in range(0, total_length, block_size)
        ],
        "attention_mask": [
            concatenated_attention_mask[i:i + block_size]
            for i in range(0, total_length, block_size)
        ],
    }
    return result

lm_ds = tokenized_ds.map(group_texts, batched=True, batch_size=1000)
print(f"LM training sequences: {len(lm_ds)}")

# 5. Create DataLoader
def collate_fn(batch):
    input_ids = torch.tensor([item["input_ids"] for item in batch], dtype=torch.long)
    attention_mask = torch.tensor([item["attention_mask"] for item in batch], dtype=torch.long)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": input_ids.clone()
    }

train_loader = DataLoader(lm_ds, batch_size=8, shuffle=True, collate_fn=collate_fn)

# 6. Check one batch
for batch in train_loader:
    print("input_ids shape:", batch["input_ids"].shape)
    print("attention_mask shape:", batch["attention_mask"].shape)
    print("labels shape:", batch["labels"].shape)
    break

