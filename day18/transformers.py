import torch
import torch.nn as nn

# x=torch.arange(32).reshape(1,4,8).float()

# print("input\n",x)
# print("Shape:",x.shape)

# heads=x.reshape(1,4,4,2)
# print(heads)
# heads=heads.transpose(1,2)

# print("head\n",heads)
# print("heads shape: ",heads.shape)

#independent Q,K,v
X=torch.randn(1,4,8)

Wq=nn.Linear(8,8)
Wk=nn.Linear(8,8)
Wv=nn.Linear(8,8)

Q=Wq(X)
K=Wk(X)
V=Wv(X)

# print("Q shape: ", Q.shape)
# print("K shape: ", K.shape)
# print("V shape: ", V.shape)

head1=torch.tensor([[[1.,2.],[3.,4.]]])
head2=torch.tensor([[[3.,4.],[7.,6.]]])

combined=torch.cat([head1,head2],dim=-1)

# print(combined)
# print(combined.shape)

#op projection
output_layer=nn.Linear(4,4)
final_output=output_layer(combined)

# print(final_output)
# print(final_output.shape)

#pos encoding
position_embedding=nn.Embedding(10,4)
positions=torch.tensor([0,1,2,3])
output=position_embedding(positions)

# print(output)
# print(output.shape)

#pos embedding with token embedding
token_embedding=nn.Embedding(100,8)
position_embedding=nn.Embedding(10,8)

token_ids=torch.tensor([5,10,25,75])

positions=torch.arange(4)
tokens=token_embedding(token_ids)
positional_vector=position_embedding(positions)

combined=tokens+positional_vector

# print("Tokens: ",tokens.shape)
# print("Positions: ",positional_vector.shape)
# print("Combined: ",combined.shape)

#casual Masking
seq_len=4

mask=torch.triu(
    torch.ones(seq_len,seq_len),
    diagonal=1
).bool()

# print(mask)

scores=torch.tensor([
    [1.,2.,3.],
    [4.,5.,6.],
    [7.,8.,9.]
])

mask=torch.triu(
    torch.ones(3,3),
    diagonal=1
).bool()

masked_scores=scores.masked_fill(
    mask,
    float("-inf")
)

# print(masked_scores)

#atten weights
weights=torch.softmax(masked_scores,dim=-1)

print(weights)

print("Row Sums:")
print(weights.sum(dim=-1))

