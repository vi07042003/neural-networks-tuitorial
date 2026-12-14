
import torch
import torch.nn as nn

# Configuration
vocab_size = 1000
embedding_dim = 4
max_sequence_length = 10

# Sample token IDs
token_ids = torch.tensor([
   [10, 20, 30, 40, 50],
    [15, 25, 35, 45, 55]
])

# 1. Token embedding layer
token_embedding = nn.Embedding(
    vocab_size,
    embedding_dim
)

# 2. Positional embedding layer
position_embedding = nn.Embedding(
    max_sequence_length,
    embedding_dim
)

# 3. Generate positions
positions = torch.arange(
    token_ids.shape[1]
)

# 4. Convert token IDs into vectors
token_vectors = token_embedding(token_ids)

# 5. Convert positions into vectors
position_vectors = position_embedding(positions)

# 6. Combine both embeddings
final_embeddings = token_vectors + position_vectors

print("Token IDs shape:", token_ids.shape)
print("Token embeddings shape:", token_vectors.shape)
print("Position embeddings shape:", position_vectors.shape)
print("Final embeddings shape:", final_embeddings.shape)

print(final_embeddings)