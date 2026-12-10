import torch
import torch.nn as nn


class TokenPositionEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, block_size, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx):
        _, seq_len = idx.shape
        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        return self.dropout(x)


if __name__ == "__main__":
    emb_layer = TokenPositionEmbedding(
        vocab_size=74,
        embedding_dim=128,
        block_size=64,
    )
    sample_ids = torch.randint(0, 74, (4, 8))
    out = emb_layer(sample_ids)
    print("Output shape:", out.shape)