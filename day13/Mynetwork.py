import torch.nn as nn
import torch


class Mynetwork(nn.Module):
    def __init__(self,x,y):
        super().__init__()

        self.layer1 = nn.Linear(2, x)
        self.layer2 = nn.Linear(x, y)

    def forward_relu(self, x):
        x = self.layer1(x)
        x = torch.relu(x)
        x = self.layer2(x)

        return x,self.layer1.weight,self.layer1.bias,self.layer2.weight,self.layer2.bias

    def forward_sigmoid(self, x):
            x = self.layer1(x)
            x = torch.relu(x)
            x = self.layer2(x)
            x = torch.sigmoid(x)
    
            return x,self.layer1.weight,self.layer1.bias,self.layer2.weight,self.layer2.bias
