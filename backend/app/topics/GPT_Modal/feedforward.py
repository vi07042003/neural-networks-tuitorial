import torch 
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self , embedding_dim , dropout = 0.1):
        super().__init__()
        self.network = nn.Sequential(

            # Expand dimensions
            nn.Linear(
                embedding_dim,
                4 * embedding_dim
            ),

            # Non-linear activation
            nn.GELU(),

            # Reduce dimensions
            nn.Linear(
                4 * embedding_dim,
                embedding_dim
            ),
            # Dropout
            nn.Dropout(dropout)
        )
    def forward( self , x):
        return self.network(x)

## Testing 
embedding_dim = 64
modal = FeedForward(embedding_dim)

x = torch.randn(4, 8, embedding_dim)  # Example input: batch_size=2, sequence_length=8, embedding_dim=64

output = modal(x)

print("Input shape: ", x.shape)
print("output_shape:" , output.shape)