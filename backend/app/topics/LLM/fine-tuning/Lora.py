import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features ,r=8 ,alpha =16):
        super().__init__()

        # original pre-trained linear layer 
        self.base = nn.Linear(in_features ,out_features)

        ## frezze the original weights
        for param in self.base.parameters():
            param.requires_grad = False

        self.r = r
        self.scaling = alpha /r

        ## traniable LoRA matrics
        self.A = nn.Parameter(torch.empty(r , in_features))
        self.B = nn.Parameter(torch.empty(out_features , r))

        ## intialize a randomly and b with zeros
        nn.init.kaiming_uniform_(self.A , a =5**0.5)

    def forward(self,x) :
        ## original model output
        original_output = self.base(x)
        # LoRA update
        lora_output = F.linear(
            F.linear(x, self.A),
            self.B
        )

        return original_output + self.scaling * lora_output


# Create LoRA layer
layer = LoRALinear(
    in_features=4096,
    out_features=4096,
    r=8,
    alpha=16
)

# Sample input
x = torch.randn(2, 10, 4096)

output = layer(x)

print("Output shape:", output.shape)

# Count trainable parameters
trainable = sum(
    p.numel() for p in layer.parameters()
    if p.requires_grad
)

print("Trainable parameters:", trainable)
