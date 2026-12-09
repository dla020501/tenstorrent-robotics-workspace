import torch
from torch import nn


class FlowMatchingStep(nn.Module):
    """Deterministic RDT2-FM objective for graph capture and CPU/NPU parity.

    Noise, time and VLM conditioning are explicit tensor inputs so a captured
    step can be replayed without sampling or scalar synchronization on host.
    The original RDTRunner and all its trainable parameters are preserved.
    """

    def __init__(self, runner):
        super().__init__()
        self.runner = runner

    def forward(self, state, actions, noise, time, language, mask):
        t = time.reshape(-1, 1, 1)
        noisy = (actions * t + noise * (1 - t)).to(actions.dtype)
        velocity = self.runner.predict_velocity(
            language, None, mask, None, state, noisy, time)
        return torch.nn.functional.mse_loss(velocity, actions - noise)
