import torch
import torch.nn as nn

x=torch.randn(1,4,8)

attention=nn.MultiheadAttention(
    embed_dim=8,
    num_heads=2,
    batch_first=True
)

mask=torch.triu(
    torch.ones(4,4,dtype=torch.bool),
    diagonal=1
)

output,weights=attention(
    x,x,x,attn_mask=mask,need_weights=True,average_attn_weights=False
)

print("input shape: ",x.shape)
print("output shape: ",output.shape)
print("attention weights shape: ",weights.shape)

print("Attention weights:")
print(weights)