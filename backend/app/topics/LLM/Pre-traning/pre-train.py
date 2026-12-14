import torch
import torch.nn as nn
import torch.optim as optim

## training 

sentences = [
    "i love ai",
    "i love python",
    "i love machine learning",
    "i study ai",
    "i study python",
    "i study machine learning"
]

## create vocabulary
words = set()

for sentence in sentences :
    words.update(sentence.split())

vocab = {
    word: idx
    for idx , word in enumerate(sorted(words))
}

vocab_size  = len(vocab)

## prepare inputs

X = []
Y = []

for sentence in sentences :
    ids = [vocab[word] for word in sentence.split()]

    for i in range(len(ids) - 1):
        X.append(ids[i])
        Y.append(ids[i + 1])

X = torch.tensor(X)
Y = torch.tensor(Y)

# Simple neural language model
class LanguageModel(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.fc = nn.Linear(
            embedding_dim, vocab_size
        )

    def forward(self, x):
        x = self.embedding(x)
        return self.fc(x)


model = LanguageModel(vocab_size, 16)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01
)

# Training
for epoch in range(500):

    optimizer.zero_grad()

    outputs = model(X)

    loss = criterion(outputs, Y)

    loss.backward()

    optimizer.step()

    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch {epoch+1}, Loss: {loss.item():.4f}"
        )

# Predict next word
def predict_next_word(word):

    model.eval()

    with torch.no_grad():

        token_id = torch.tensor([vocab[word]])

        output = model(token_id)

        predicted_id = torch.argmax(output, dim=1).item()

        id_to_word = {
            idx: word
            for word, idx in vocab.items()
        }

        return id_to_word[predicted_id]


print("Next word after i:", predict_next_word("i"))
print("Next word after love:", predict_next_word("love"))
