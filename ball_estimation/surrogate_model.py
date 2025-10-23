# surrogate_model.py
import torch
import torch.nn as nn

class TinySurrogate(nn.Module):
    """
    Input: state vector [px,py,pz,vx,vy,vz, omega_z] (or adapt)
    Output: predicted intersection [x,z,t_hit]
    """
    def __init__(self, in_dim=7, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3)  # x, z, t_hit
        )

    def forward(self, x):
        return self.net(x)
