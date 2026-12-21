from transformers import AutoTokenizer
import torch
import torch.nn as nn

#tokenize
texts=["hello", "i love AI","I am learning NLP",
"this is my first AI program"]

tokenizer=AutoTokenizer.from_pretrained("bert-base-uncased")

for text in texts:
    tokens= tokenizer.tokenize(text)
    id=tokenizer.encode(
        text,
        add_special_tokens=False
    )

    print("Text: ",text)
    print("Tokens: ",tokens)
    print("Token IDs: ",id)
    print("characters: ",len(text))
    print("Tokens: ",len(id))

#embed
embedding=nn.Embedding(
    num_embeddings=100,
    embedding_dim=8
)

token_ids=torch.tensor([1,5,10])
vectors=embedding(token_ids)

print("vectors: ",vectors)
print(vectors.shape)