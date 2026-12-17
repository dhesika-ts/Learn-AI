import torch
import torch.nn as nn

from torch.utils.data import TensorDataset,DataLoader
from StudentModel import StudentModel

from Mynetwork import Mynetwork



def main():
    learn_tensor()

    torch.manual_seed(47)

    #synthetic data
    x=torch.rand(200,2)

    #labels
    y=(
        (x[:,0]*0.7+x[:,1]*0.3)>0.5
    ).float().unsqueeze(1)

    X_train=x[:160]
    y_train=y[:160]

    X_test=x[160:]
    y_test=y[160:]

    train_dataset= TensorDataset(X_train,y_train)

    train_loader= DataLoader(
        train_dataset,
        batch_size=16,
        shuffle=True
    )

    sm=StudentModel()

    criterion=nn.BCEWithLogitsLoss() #loss fn

    #optimizer
    optimizer=torch.optim.Adam(
        sm.parameters(),
        lr=0.01
    )

    #training loop
    epochs=100

    for epoch in range(epochs):
        sm.train()

        total_loss=0.0

        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            logits=sm(batch_X)
            loss=criterion(logits,batch_y) #loss

            loss.backward()

            optimizer.step()

            total_loss+=loss.item() * len(batch_X)

        avg_loss=total_loss/len(train_dataset)

        if (epoch+1) % 10 ==0:
            print(
                f"Epoch {epoch+1}, "
                f"Loss {avg_loss:.4f}"
            )

    sm.eval()

    with torch.no_grad():
        test_logits=sm(X_test)

        probabilities=torch.sigmoid(test_logits)
        predictions=(probabilities>=0.5).float()

        accuracy=(
            predictions==y_test
        ).float().mean()

    print(f"Test accuracy: {accuracy}")


    # mn=Mynetwork(4,2)
    # print(mn)

    # y,l1w,l1b,l2w,l2b=mn.forward_relu(torch.tensor([2.0,4.0]))
    # print(y)
    # print(f"Layer1 weight: {l1w}")
    # print(f"Layer1 Bias: {l1b}")
    # print(f"Layer2 weight: {l2w}")
    # print(f"Layer2 Bias: {l2b}")


    # mn2=Mynetwork(4,1)
    # print(f"Model2{mn2}")
    
    # y,l1w,l1b,l2w,l2b=mn2.forward_sigmoid(torch.tensor([2.0,4.0]))
    # print(y)
    # print(f"Layer1 weight: {l1w}")
    # print(f"Layer1 Bias: {l1b}")
    # print(f"Layer2 weight: {l2w}")
    # print(f"Layer2 Bias: {l2b}")

    sm=StudentModel()


    


def learn_tensor():
    x=torch.tensor([1,4,5])
    print(x.shape)
    
    y=torch.randn(2,3,5)
    print(y.shape)

    z=torch.tensor(3.0,requires_grad=True)
    x=x*z
    z.backward()

    print(z.grad)

    with torch.no_grad():
        x=x**z
        print(x.requires_grad)

    print("Tensor completed")

if __name__ == "__main__":
    main()