import torch
import torch.nn as nn
from attention import MultiHeadCausalAttention
from feedforward import FeedForward


class GPTBlock(nn.Module):

    def __init__(
        self,
        embedding_dim,
        num_heads,
        block_size,
        dropout=0.1
    ):
        super().__init__()

        # Layer Normalization
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

        # Multi-head causal attention
        self.attention = MultiHeadCausalAttention(
            embedding_dim,
            num_heads,
            block_size,
            dropout
        )

        # Feed-forward network
        self.feedforward = FeedForward(
            embedding_dim,
            dropout
        )

    def forward(self, x):

        # Attention + residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward + residual connection
        x = x + self.feedforward(self.ln2(x))

        return x


# Testing
if __name__ == "__main__":

    embedding_dim = 128
    num_heads = 4
    block_size = 128

    model = GPTBlock(
        embedding_dim,
        num_heads,
        block_size
    )   

    x = torch.randn(4, 8, embedding_dim)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    assert output.shape == x.shape