import torch
import tiktoken

# Load GPT-2 BPE tokenizer
enc = tiktoken.get_encoding("gpt2")
vocab_size = enc.n_vocab  # 50257


def encode(text):
    return enc.encode(text)


def decode(tokens):
    return enc.decode(tokens)


# Read dataset and encode into a 1D token tensor
with open("dataset/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

data = torch.tensor(encode(text), dtype=torch.long)

if __name__ == "__main__":
    print("vocab size:", vocab_size)
    print("total tokens:", len(data))
    print("original text:", text[:100])
    print("encoded text:", data[:20])
    print("decoded text:", decode(data[:20].tolist()))