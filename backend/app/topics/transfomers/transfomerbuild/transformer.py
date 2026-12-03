import torch 
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, num_heads ,dropout=0.1):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)

        self.output = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
            self, query, key, value,
            attn_mask=None,
            key_padding_mask=None
    ):
        batch_size = query.size(0)
        query_len = query.size(1)
        key_len = key.size(1)


        Q = self.query(query)
        K = self.key(key)
        V = self.value(value)

        ## split into multiple heads
        Q = Q.view(batch_size, query_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, key_len, self.num_heads, self.head_dim).transpose(1, 2)


        ## attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        ## applying casual masking 
        if attn_mask is not None:
            scores = scores.masked_fill(attn_mask , float('-inf'))

            # Apply padding mask
            if key_padding_mask is not None:
                scores = scores.masked_fill(
                    key_padding_mask.unsqueeze(1).unsqueeze(2),
                    float('-inf')
                )

        ## softmax
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        context = weights @ V

        # Join attention heads
        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size, query_len,
            self.num_heads * self.head_dim
        )

        output = self.output(context)

        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]



class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
        nn.Linear(d_model, d_ff),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(d_ff, d_model)
        )
    def forward(self, x):
        return self.network(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.mha = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForwardNetwork(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        # Multi-head attention
        attn_output = self.mha(x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
        x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward network
        ffn_output = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_output))
        return x



class Encoder(nn.Module):

    def __init__(
        self, d_model, num_heads,
        d_ff, num_layers, dropout=0.1
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            EncoderLayer(
                d_model, num_heads, d_ff, dropout
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, src_padding_mask=None):
        for layer in self.layers:
            x = layer(
            x,
            key_padding_mask=src_padding_mask
        )
            return x





class DecoderLayer(nn.Module):

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.cross_attention = MultiHeadAttention(
            d_model, num_heads, dropout
        )

        self.ffn = FeedForwardNetwork(
            d_model, d_ff, dropout
        )

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x, memory,
        tgt_mask=None,
        tgt_padding_mask=None,
        memory_padding_mask=None
    ):

        # 1. Masked self-attention
        attention_output = self.self_attention(
            x, x, x,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_padding_mask
        )

        x = self.norm1(
            x + self.dropout(attention_output)
        )

        # 2. Cross-attention
        cross_output = self.cross_attention(
            x, memory, memory,
            key_padding_mask=memory_padding_mask
        )

        x = self.norm2(
            x + self.dropout(cross_output)
        )

        # 3. Feed-forward network
        ffn_output = self.ffn(x)

        x = self.norm3(
            x + self.dropout(ffn_output)
        )

        return x



class Decoder(nn.Module):

    def __init__(
        self, d_model, num_heads,
        d_ff, num_layers, dropout=0.1
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            DecoderLayer(
                d_model, num_heads, d_ff, dropout
            )
            for _ in range(num_layers)
        ])

    def forward(
        self, x, memory,
        tgt_mask=None,
        tgt_padding_mask=None,
        memory_padding_mask=None
    ):

        for layer in self.layers:

            x = layer(
                x,
                memory,
                tgt_mask,
                tgt_padding_mask,
                memory_padding_mask
            )

        return x


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

VOCAB_SIZE = 23

class Transformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=64,
        num_heads=4,
        d_ff=128,
        num_layers=2,
        dropout=0.1
    ):
        super().__init__()

        self.d_model = d_model

        self.embedding = nn.Embedding(
            vocab_size, d_model,
            padding_idx= PAD_ID
        )

        self.position = PositionalEncoding(d_model)

        self.encoder = Encoder(
            d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.decoder = Decoder(
            d_model, num_heads,
            d_ff, num_layers, dropout
        )

        self.output_layer = nn.Linear(
            d_model, vocab_size
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, src, tgt):

        # Padding masks
        src_padding_mask = src.eq(PAD_ID)
        tgt_padding_mask = tgt.eq(PAD_ID)

        # Embeddings + positional encoding
        src_emb = self.embedding(src)
        src_emb = src_emb * math.sqrt(self.d_model)
        src_emb = self.dropout(self.position(src_emb))

        tgt_emb = self.embedding(tgt)
        tgt_emb = tgt_emb * math.sqrt(self.d_model)
        tgt_emb = self.dropout(self.position(tgt_emb))

        # Encoder
        memory = self.encoder(
            src_emb,
            src_padding_mask
        )

        # Causal mask: True means future position is blocked
        tgt_len = tgt.size(1)

        causal_mask = torch.triu(
            torch.ones(
                tgt_len, tgt_len,
                dtype=torch.bool,
                device=tgt.device
            ),
            diagonal=1
        )

        # Decoder
        decoder_output = self.decoder(
            tgt_emb,
            memory,
            tgt_mask=causal_mask,
            tgt_padding_mask=tgt_padding_mask,
            memory_padding_mask=src_padding_mask
        )

        # Vocabulary logits
        logits = self.output_layer(decoder_output)

        return logits

def create_batch(batch_size, max_len, device):
    lengths = torch.randint(3, max_len + 1, (batch_size,))

    src = torch.full(
        (batch_size, max_len + 1),
        PAD_ID,
        dtype=torch.long
    )

    tgt = torch.full(
        (batch_size, max_len + 2),
        PAD_ID,
        dtype=torch.long
    )

    for i, length in enumerate(lengths.tolist()):
        tokens = torch.randint(3, VOCAB_SIZE, (length,))

        src[i, :length] = tokens
        src[i, length] = EOS_ID

        tgt[i, 0] = BOS_ID
        tgt[i, 1:length + 1] = tokens
        tgt[i, length + 1] = EOS_ID

    return src.to(device), tgt.to(device)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = Transformer(
    vocab_size=VOCAB_SIZE,
    d_model=64,
    num_heads=4,
    d_ff=128,
    num_layers=2
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.0003
)

for step in range(1, 301):

    model.train()

    src, tgt = create_batch(
        batch_size=32,
        max_len=8,
        device=device
    )

    # Teacher forcing:
    # Decoder receives all target tokens except the last
    decoder_input = tgt[:, :-1]

    # Expected predictions:
    # All target tokens except the first
    expected_output = tgt[:, 1:]

    # Forward pass
    logits = model(src, decoder_input)

    # Calculate loss
    loss = F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE),
        expected_output.reshape(-1),
        ignore_index=PAD_ID
    )

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    # Prevent excessively large gradients
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=1.0
    )

    # Update weights
    optimizer.step()

    if step % 50 == 0:
        print(
            f"Step: {step}, Loss: {loss.item():.4f}"
        )

def predict(model, src, max_len=10):

    model.eval()

    with torch.no_grad():

        # 1. Encode source sentence
        src_emb = model.embedding(src)
        src_emb = src_emb * math.sqrt(model.d_model)
        src_emb = model.dropout(model.position(src_emb))

        memory = model.encoder(
            src_emb,
            src.eq(PAD_ID)
        )

        # 2. Start decoder with BOS token
        output = torch.tensor(
            [[BOS_ID]],
            device=src.device
        )

        # 3. Generate tokens one by one
        for _ in range(max_len):

            tgt_emb = model.embedding(output)
            tgt_emb = tgt_emb * math.sqrt(model.d_model)
            tgt_emb = model.dropout(model.position(tgt_emb))

            tgt_len = output.size(1)

            causal_mask = torch.triu(
                torch.ones(
                    tgt_len,
                    tgt_len,
                    device=src.device,
                    dtype=torch.bool
                ),
                diagonal=1
            )

            decoder_output = model.decoder(
                tgt_emb,
                memory,
                tgt_mask=causal_mask,
                tgt_padding_mask=output.eq(PAD_ID),
                memory_padding_mask=src.eq(PAD_ID)
            )

            logits = model.output_layer(decoder_output)

            # Predict next token
            next_token = logits[:, -1, :].argmax(
                dim=-1,
                keepdim=True
            )

            output = torch.cat(
                [output, next_token],
                dim=1
            )

            if next_token.item() == EOS_ID:
                break

    return output

id_to_token = {
    0: "<PAD>",
    1: "<BOS>",
    2: "<EOS>",
    3: "I",
    4: "love",
    5: "AI",
    6: "learning"
}

def decode(token_ids):

    words = []

    for token_id in token_ids:
        token_id = token_id.item()

        if token_id == EOS_ID:
            break

        if token_id not in (PAD_ID, BOS_ID):
            words.append(id_to_token.get(token_id, "<UNK>"))

    return " ".join(words)

src = torch.tensor(
    [[3, 4, 5, 6, EOS_ID]],
    device=device
)

predicted_ids = predict(model, src)

print("Predicted IDs:", predicted_ids)
print("Predicted sentence:", decode(predicted_ids[0])) 


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


torch.save(
    model.state_dict(),
    "mini_transformer.pth"
)	