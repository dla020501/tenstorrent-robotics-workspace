"""프로젝트 모듈을 import하지 않는 기본 ELU 자동 미분 최소 재현."""
import json
import os

os.environ.setdefault('PJRT_DEVICE', 'TT')
os.environ.setdefault('XLA_STABLEHLO_COMPILE', '1')

import torch
import torch_xla

device = torch_xla.device()
values = torch.tensor([[-3., -1., -.1, 0., .1, 1., 3.]])
cpu_x = values.clone().requires_grad_(True)
npu_x = values.to(device).detach().requires_grad_(True)
cpu_y = torch.nn.ELU()(cpu_x)
npu_y = torch.nn.ELU()(npu_x)
cpu_y.backward(torch.ones_like(cpu_y))
npu_y.backward(torch.ones_like(npu_y))
torch_xla.sync(wait=True)
print(json.dumps({
    'input': values.tolist(),
    'cpu_output': cpu_y.detach().tolist(),
    'npu_output': npu_y.detach().cpu().tolist(),
    'cpu_gradient': cpu_x.grad.tolist(),
    'npu_gradient': npu_x.grad.cpu().tolist(),
    'torch': torch.__version__, 'torch_xla': torch_xla.__version__,
}, indent=2))
