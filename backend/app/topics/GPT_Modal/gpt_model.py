import torch
import torch.nn as nn
import torch.nn.functional as F
from gpt_block import GPTBlock


class GPTLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim,
        num_heads,
        num_layers,
        block_size,
        dropout=0.1,
    ):
        super().__init__()

        self.block_size = block_size

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim,
        )

        # Stack GPT blocks
        self.blocks = nn.Sequential(*[
            GPTBlock(
                embedding_dim,
                num_heads,
                block_size,
                dropout,
            )
            for _ in range(num_layers)
        ])

        # Final normalization
        self.final_ln = nn.LayerNorm(embedding_dim)

        # Language model head
        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size,
        )

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.6, top_k=40):
        self.eval()
        safe_temp = max(float(temperature), 1e-6)
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens
            idx_cond = idx[:, -self.block_size :]
            # Forward pass -> (B, T, vocab_size), focus on last time step -> (B, vocab_size)
            logits = self(idx_cond)[:, -1, :] / safe_temp
            # Optionally keep only the top_k highest logits
            if top_k is not None and top_k > 0:
                k = min(int(top_k), logits.size(-1))
                v, _ = torch.topk(logits, k)
                logits[logits < v[:, [-1]]] = float("-inf")
            # Convert logits to probabilities and sample next token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            # Append sampled token to running sequence
            idx = torch.cat((idx, next_token), dim=1)
        self.train()
        return idx

    def forward(self, idx):

        B, T = idx.shape

        # Token embeddings
        token_emb = self.token_embedding(idx)

        # Position indices
        positions = torch.arange(
            T,
            device=idx.device,
        )

        # Positional embeddings
        pos_emb = self.position_embedding(positions)

        # Combine token and positional embeddings
        x = token_emb + pos_emb

        # Pass through GPT blocks
        x = self.blocks(x)

        # Final LayerNorm
        x = self.final_ln(x)

        # Generate logits
        logits = self.lm_head(x)

        return logits


# Testing
if __name__ == "__main__":

    vocab_size = 100
    embedding_dim = 256
    num_heads = 8
    num_layers = 6
    block_size = 128

    model = GPTLanguageModel(
        vocab_size,
        embedding_dim,
        num_heads,
        num_layers,
        block_size,
    )

    # Batch of 4 sequences, each containing 8 tokens
    idx = torch.randint(
        0,
        vocab_size,
        (4, 8),
    )

    logits = model(idx)

    print("Input shape:", idx.shape)
    print("Output shape:", logits.shape)

    generated = model.generate(
        torch.tensor([[1, 2, 3]]),
        max_new_tokens=10,
        temperature=0.6,
        top_k=40,
    )
    print("Generated shape:", generated.shape)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")