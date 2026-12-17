import torch.nn as nn

class StudentModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.network=nn.Sequential(
            nn.Linear(2,4),
            nn.ReLU(),
            nn.Linear(4,1)
        )

    def forward(self,X):
        return self.network(X)

    
