"""Checkpoint-compatible MLPs, independent of Isaac Lab."""
import torch
from torch import nn
from .paths import HIGH_CHECKPOINT, LOW_EXPORTED


def mlp(dimensions):
    layers = []
    for i, (left, right) in enumerate(zip(dimensions, dimensions[1:])):
        layers.append(nn.Linear(left, right))
        if i < len(dimensions) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp([52, 128, 128, 9])
        self.critic = mlp([104, 128, 128, 1])
        self.std = nn.Parameter(torch.ones(9))

    def distribution(self, observations):
        mean = self.actor(observations)
        return torch.distributions.Normal(mean, self.std.clamp(min=1e-8).expand_as(mean), validate_args=False)

    def forward(self, observations):
        return self.actor(observations)


def load_policy(checkpoint=None):
    policy = ActorCritic()
    payload = torch.load(checkpoint or HIGH_CHECKPOINT, map_location='cpu', weights_only=True)
    state = payload.get('model_state_dict', payload)
    policy.load_state_dict(state, strict=True)
    return policy


def load_locomotion():
    exported = torch.jit.load(str(LOW_EXPORTED), map_location='cpu').eval()
    policy = mlp([45, 128, 128, 128, 12])
    policy.load_state_dict({key.removeprefix('actor.'): value for key, value in exported.state_dict().items() if key.startswith('actor.')}, strict=True)
    policy.requires_grad_(False)
    return policy.eval()
