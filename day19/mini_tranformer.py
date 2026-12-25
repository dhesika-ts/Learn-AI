import torch
import torch.nn as nn

class MiniTransformerBlock(nn.Module):
    def __init__(self,d_model=8,num_heads=2):
        super().__init__()

        self.attention=nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            batch_first=True
        )

        self.norm1=nn.LayerNorm(d_model)
        self.norm2=nn.LayerNorm(d_model)

        self.ffn=nn.Sequential(
            nn.Linear(d_model,32),
            nn.ReLU(),
            nn.Linear(32,d_model)
        )

    def forward(self,X):
        seq_len=X.shape[1]

        #causal mask
        mask=torch.triu(
            torch.ones(
                seq_len,seq_len,device=X.device,dtype=torch.bool
            ),
            diagonal=1
        )

        #first norm
        normalized=self.norm1(X)

        #causal self-attention
        attn_output,_=self.attention(normalized,normalized,normalized,attn_mask=mask)

        #first residual connection
        X=X+attn_output

        #second norm
        normalized=self.norm2(X)

        #feed forward network
        ffn_output=self.ffn(normalized)

        #second residual conn
        X=X+ffn_output

        return X

X=torch.randn(1,4,8)

block=MiniTransformerBlock(d_model=8,num_heads=2)

output=block(X)

print("Input Shape: ",X.shape)
print("Output Shape: ",output.shape)