"""Trace the published upper MAPush policy's deterministic actor and verify against its author entrypoint."""
from pathlib import Path
import sys,torch,json,hashlib
out=Path(__file__).resolve().parent
upper=Path('/data/s2/minseok/fp32-nov29/upper')
sys.path[:0]=[str(upper),str(upper/'deps')]
from upper_checkpoint import load_checkpoint
src=Path('/workspace/workspace/MAPush/resources/goals_net/example.pt')
model=load_checkpoint(src);net=model.models['policy']
raw=torch.load(upper/'input.pt',weights_only=True)
obs=raw['obs'][:32].contiguous()
class Wrapper(torch.nn.Module):
    def __init__(self,net):
        super().__init__();self.base=net.base;self.head=net.act.action_out.fc_mean
    def forward(self,x):return self.head(self.base(x))
with torch.no_grad():
    wrapper=Wrapper(net).eval()
    orig=model.act(obs,torch.zeros(len(obs),1,64),torch.ones(len(obs),1),deterministic=True)[0]
    assert torch.equal(wrapper(obs),orig)
    model=torch.jit.trace(wrapper,obs)
    assert torch.equal(model(obs),orig)
    model.save(str(out/'mapush-author.pt'))
    (out/'mapush-export.json').write_text(json.dumps(dict(checkpoint_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),source='MAPush/resources/goals_net/example.pt',tensor_match_with_original=True,observations=len(obs),trace=str(model.inlined_graph)),indent=2))
