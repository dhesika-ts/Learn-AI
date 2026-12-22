import torch
import math

Q=torch.tensor([
    [1.0,0.0],
    [0.0,1.0],
    [1.0,1.0]
])

K=torch.tensor([
    [1.0,0.0],
    [0.0,1.0],
    [1.0,1.0]
])

V=torch.tensor([
    [10.0,0.0],
    [0.0,20.0],
    [5.0,5.0]
])

scores=torch.matmul(Q,K.transpose(0,1))

print(scores)

dk=Q.shape[-1]
print("dk",dk)
scaled_scores=scores/math.sqrt(dk)

weights=torch.softmax(scaled_scores,dim=-1)

print("Scaled Scores")
print(scaled_scores)
print("Attention Weights")
print(weights)

print("validation")
print(weights.sum(dim=-1))

output=torch.matmul(weights,V)

print("Attention Output")
print(output)
print(output.shape)