import torch 
from torch import nn
import torch.nn.functional as F

class DQN(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim=256, enable_dueling=True): 
        super(DQN, self).__init__()

        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.enable_dueling = enable_dueling

        if self.enable_dueling: 
            self.fc_value = nn.Linear(hidden_dim, 256)
            self.value = nn.Linear(256, 1)

            self.fc_advantage = nn.Linear(hidden_dim, 256)
            self.advantage = nn.Linear(256, action_dim)

        else: 
            self.output = nn.Linear(hidden_dim, action_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))

        if self.enable_dueling:
            # Value calc
            v = F.relu(self.fc_value(x))
            V = self.value(v)

            # Advantages calc
            a = F.relu(self.fc_advantage(x))
            A = self.advantage(a)

            # Calc Q
            Q = V + A - torch.mean(A, dim=1, keepdim=True)

        else:
            Q = self.output(x)

        return Q

if __name__ == "__main__":
    state_dim = 12
    action_dim = 2
    model = DQN(state_dim, action_dim)
    state = torch.randn((1, state_dim))
    q_values = model(state)
    print(q_values) 