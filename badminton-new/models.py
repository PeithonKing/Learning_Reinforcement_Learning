import torch
import torch.nn as nn


class HiddenLayer(nn.Module):
    def __init__(self, input_dim, output_dim, activation=nn.ReLU):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.activation = activation()
    def forward(self, x):
        return self.activation(self.linear(x))


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim=6, hidden_dim=256, hidden_layers=2):
        super().__init__()
        layers = [HiddenLayer(state_dim, hidden_dim)]
        for _ in range(hidden_layers - 1):
            layers.append(HiddenLayer(hidden_dim, hidden_dim))

        layers.append(nn.Linear(hidden_dim, action_dim))
        self.net = nn.Sequential(*layers)

        # output: [
            # 0: mode_gate: sigmoid
            # 1: r: sigmoid
            # 2: theta: sigmoid
            # 3: phi: tanh
            # 4: ax: tanh
            # 5: ay: tanh
        # ]

        self.sigmoid_idx = [0, 1, 2]
        self.tanh_idx = [3, 4, 5]

    def forward(self, x, sigma=None):
        raw_outputs = self.net(x)
        if sigma: raw_outputs = raw_outputs + torch.randn_like(raw_outputs) * sigma
        actions = raw_outputs.clone()
        actions[..., self.sigmoid_idx] = torch.sigmoid(raw_outputs[..., self.sigmoid_idx])
        actions[..., self.tanh_idx] = torch.tanh(raw_outputs[..., self.tanh_idx])
        return actions


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, hidden_layers=2):
        super().__init__()
        layers = [HiddenLayer(state_dim + action_dim, hidden_dim)]
        for _ in range(hidden_layers - 1):
            layers.append(HiddenLayer(hidden_dim, hidden_dim))
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state, action):
        x = torch.cat([state, action], dim=-1)
        return self.net(x)
