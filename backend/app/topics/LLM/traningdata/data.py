import torch 
import torch.nn as nn
import re
import random
from torch.utils.data import Dataset , DataLoader

documents = [
    "Artificial intelligence uses neural networks.",
    "Machine learning learns patterns from data.",
    "Deep learning uses multiple neural layers.",
    "Transformers use attention mechanisms.",
    "GPT predicts the next token.",
    "Tokenization converts text into tokens.",
    "Embeddings convert token IDs into vectors.",
    "Backpropagation calculates gradients.",
    "Adam optimizer updates model parameters.",
    "Python is useful for machine learning."
]


## split documents

random.seed(42)
random.shuffle(documents)

train_docs = documents[:8]
val_docs = documents[8:9]
test_docs =documents[9:]

## simple tokenizer

def tokenize(text) :
    return re.findall(r"\w+|[^\w\s]",text.lower())


## build vocabulary
special_tokens = ["<PAD>", "<UNK>", "<EOS>"]

vocab = {
    token: idx
    for idx, token in enumerate(special_tokens)
}

for document in train_docs:
    for token in tokenize(document):
        if token not in vocab:
            vocab[token] = len(vocab)

vocab_size = len(vocab)

print("Vocabulary size:", vocab_size)

# ---------------------------------
# 4. Convert documents into IDs
# ---------------------------------

def encode_document(document):
    tokens = tokenize(document)

    ids = [
        vocab.get(token, vocab["<UNK>"])
        for token in tokens
    ]

    # End of document token
    ids.append(vocab["<EOS>"])

    return ids

train_ids = [encode_document(d) for d in train_docs]
val_ids = [encode_document(d) for d in val_docs]
test_ids = [encode_document(d) for d in test_docs]

# ---------------------------------
# 5. Create next-token dataset
# ---------------------------------

class NextTokenDataset(Dataset):

    def __init__(self, documents, sequence_length):
        self.samples = []

        for ids in documents:

            for i in range(
                len(ids) - sequence_length
            ):

                chunk = ids[
                    i:i + sequence_length + 1
                ]

                self.samples.append(chunk)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        chunk = torch.tensor(
            self.samples[index],
            dtype=torch.long
        )

        inputs = chunk[:-1]
        targets = chunk[1:]

        return inputs, targets


# ---------------------------------
# 6. Create datasets
# ---------------------------------

sequence_length = 4

train_dataset = NextTokenDataset(
    train_ids, sequence_length
)

val_dataset = NextTokenDataset(
    val_ids, sequence_length
)

test_dataset = NextTokenDataset(
    test_ids, sequence_length
)

# ---------------------------------
# 7. Create DataLoaders
# ---------------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=2,
    shuffle=False
)

# ---------------------------------
# 8. Inspect one batch
# ---------------------------------

inputs, targets = next(iter(train_loader))

print("\nInput shape:", inputs.shape)
print("Target shape:", targets.shape)

print("\nInputs:")
print(inputs)

print("\nTargets:")
print(targets)