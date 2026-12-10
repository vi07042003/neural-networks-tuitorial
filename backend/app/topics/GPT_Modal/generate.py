import torch
from tokenizer import vocab_size, encode, decode
from gpt_model import GPTLanguageModel

# Match the architecture hyperparameters used during training
block_size = 128
embedding_dim = 256
num_heads = 8
num_layers =6
dropout = 0.25
device = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)

model = GPTLanguageModel(
    vocab_size=vocab_size,
    embedding_dim=embedding_dim,
    num_heads=num_heads,
    num_layers=num_layers,
    block_size=block_size,
    dropout=dropout,
).to(device)

model.load_state_dict(torch.load("gpt_checkpoint.pt", map_location=device))

# Optional starting prompt (must use characters present in dataset/input.txt)
start_text = "a boy name tim"
context = torch.tensor([encode(start_text)], dtype=torch.long, device=device)

generated_ids = model.generate(context, 
max_new_tokens=100 ,
temperature = 0.7 ,
top_k = 40,
)[0].tolist()
print(decode(generated_ids))