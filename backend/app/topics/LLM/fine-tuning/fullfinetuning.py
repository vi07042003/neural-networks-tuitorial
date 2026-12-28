
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# 1. Load pre-trained GPT-2
model_name = "openai-community/gpt2"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# 2. Enable training for all parameters
for param in model.parameters():
    param.requires_grad = True

# 3. Prepare dataset
texts = [
    "Diabetes is a metabolic disease.",
    "Insulin helps regulate blood glucose.",
    "Blood pressure measures the force of blood against arteries."
]

inputs = tokenizer(
    texts,
    padding=True,
    truncation=True,
    return_tensors="pt"
)

inputs["labels"] = inputs["input_ids"].clone()

# Ignore padding tokens in loss
inputs["labels"][inputs["attention_mask"] == 0] = -100

# 4. Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

# 5. Early stopping configuration
epochs = 30
patience = 2
best_loss = float("inf")
counter = 0

# 6. Training loop
model.train()

for epoch in range(epochs):

    optimizer.zero_grad()

    outputs = model(**inputs)

    loss = outputs.loss

    loss.backward()

    optimizer.step()

    current_loss = loss.item()

    print(
        f"Epoch: {epoch + 1}, "
        f"Loss: {current_loss:.4f}"
    )

    # Early stopping
    if current_loss < best_loss:

        best_loss = current_loss
        counter = 0

        # Save best model
        torch.save(model.state_dict(), "best_gpt2.pt")

    else:

        counter += 1

        print(f"No improvement: {counter}/{patience}")

    if counter >= patience:

        print("Early stopping triggered!")
        break
