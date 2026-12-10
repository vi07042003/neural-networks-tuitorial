
import torch
import torch.nn as nn
import math


class MultiHeadCausalAttention(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        block_size,
        dropout=0.1
    ):

        super().__init__()

        assert embedding_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads

        # Q, K and V projections
        self.query = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.key = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.value = nn.Linear(
            embedding_dim, embedding_dim
        )

        # Output projection
        self.output = nn.Linear(
            embedding_dim, embedding_dim
        )

        self.dropout = nn.Dropout(dropout)

        # Causal mask
        mask = torch.tril(
            torch.ones(block_size, block_size)
        )

        self.register_buffer("mask", mask)

    def forward(self, x):

        B, T, C = x.shape
    
        # Generate Q, K, V
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        # Split into multiple heads
        Q = Q.view(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        K = K.view(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        V = V.view(
            B, T, self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Attention scores
        scores = Q @ K.transpose(-2, -1)

        # Scale
        scores = scores / math.sqrt(self.head_dim)

        # Apply causal mask
        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        # Softmax
        weights = torch.softmax(scores, dim=-1)

        weights = self.dropout(weights)

        # Weighted values
        output = weights @ V

        # Combine heads
        output = output.transpose(1, 2).contiguous()

        output = output.view(B, T, C)

        # Final projection
        output = self.output(output)

        return output


# Testing
embedding_dim = 128
num_heads = 4
block_size = 128

model = MultiHeadCausalAttention(
    embedding_dim,
    num_heads,
    block_size
)

x = torch.randn(4, 8, embedding_dim)

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
