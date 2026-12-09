"""Trace only the deterministic mean of the trusted command checkpoint for Python 3.8."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from upper_rollout import MID, load_checkpoint, act


class Mean(torch.nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.base=policy.base
        self.mean=policy.act.action_out.fc_mean

    def forward(self, obs):
        return self.mean(self.base(obs))


if __name__=='__main__':
    m=load_checkpoint(MID)
    x=torch.randn(256,8,generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        jit=torch.jit.trace(Mean(m.models['policy']),x[:2])
        error=(act(m,x)-jit(x)).abs().max().item()
        assert error==0.
        path=Path(__file__).parent/'mid_mean.jit'
        jit.save(str(path))
        print('256 inputs, OpenRL.act vs candidate JIT max abs:',error)
