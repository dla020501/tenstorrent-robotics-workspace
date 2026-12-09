import json, os
from pathlib import Path
import torch, ttnn
from upper_checkpoint import load_checkpoint
from upper_tt import ActorTT
root = Path(os.environ.get('MAPUSH_ROOT', '/workspace/workspace/MAPush'))
m = load_checkpoint(root/'resources/goals_net/example.pt')
s = torch.Generator().manual_seed(38)
x = torch.randn((32,26), generator=s)
cpu, _ = m.act(x, torch.zeros(32,1,64), torch.ones(32,1), deterministic=True)
dev = ttnn.open_device(device_id=0)
try:
    a = ActorTT(m.models['policy'],dev)
    y = a.forward(x)
    print(json.dumps(dict(probe='synthetic, operator smoke only',max_abs=(cpu-y).abs().max().item(),
          cos=torch.nn.functional.cosine_similarity(cpu.flatten(),y.flatten(),dim=0).item(),
          max_abs_one=(a.forward(x[:1])-cpu[:1]).abs().max().item())))
finally: ttnn.close_device(dev)
