import copy
import torch.nn as nn
import torch


from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(47)

X=torch.randn(1000,10)

scores=(
    X[:,0]+0.8*X[:,1]-0.5*X[:,2]+0.2*torch.randn(1000)
)

y=(scores>0).float().unsqueeze(1)

X_train=X[:700]
y_train=y[:700]

X_test=X[700:]
y_test=y[700:]


train_loader=DataLoader(
    TensorDataset(X_train,y_train),
    batch_size=32,
    shuffle=True
)

val_loader=DataLoader(
    TensorDataset(X_test,y_test),
    batch_size=32
)

#residual block
class ResidualBlock(nn.Module):

    def __init__(self,features):
        super().__init__()

        self.network=nn.Sequential(
            nn.LayerNorm(features),
            nn.Linear(features,features),
            nn.ReLU(),
            nn.Dropout(0.01),
            nn.Linear(features,features)
        )

    def forward(self,X):
        return X+self.network(X)


#neural network
class RegularizedNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.inputlayer=nn.Linear(10,32)
        self.residualBlock=ResidualBlock(32)
        self.outputlayer=nn.Linear(32,1)

    def forward(self,x):

        x=torch.relu(self.inputlayer(x))
        x=self.residualBlock(x)
        x=self.outputlayer(x)
        return x

model=RegularizedNetwork()

#loss and opt
criterion=nn.BCEWithLogitsLoss()

optimizer=torch.optim.AdamW(
    model.parameters(),
    lr=0.01,
    weight_decay=0.01
)

#train helper
def train_one_batch(model,loader):
    model.train()
    total_loss=0.0

    for batch_x,batch_y in loader:
        optimizer.zero_grad()

        logits=model(batch_x)
        loss=criterion(logits,batch_y)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()*len(batch_x)

    return total_loss/len(loader.dataset)

#val helper
def validate(model,loader):
    model.eval()
    total_loss=0.0
    
    for batch_x,batch_y in loader:

        logits=model(batch_x)
        loss=criterion(logits,batch_y)

        total_loss+=loss.item()*len(batch_x)

    return total_loss/len(loader.dataset)

#train with early stopping
best_val_loss=float("inf")
best_weights=None

patience=10
counter=0

for epoch in range(100):
    train_loss=train_one_batch(model,train_loader)
    val_loss=validate(model,val_loader)

    if val_loss<best_val_loss:
        best_val_loss=val_loss

        best_weights=copy.deepcopy(
            model.state_dict()
        )

        counter=0
    else:
        counter+=1

    if counter>patience:
        print("early stopping")
        break

#best model
model.load_state_dict(best_weights)

#test eval
model.eval()

with torch.no_grad():
    logits=model(X_test)
    probabilities=torch.sigmoid(logits)

    predictions=(probabilities>=0.5).float()

    accuracy=(
        predictions==y_test
    ).float().mean()

print("Test accuracy",accuracy.item())