"""Compare fixed denoising activations and genuine action chunks from three recorded demonstrations."""
import sys,os,json
from pathlib import Path
import torch
torch.set_float32_matmul_precision('highest')
here=Path(__file__).resolve().parent
kind=sys.argv[1];src=(here/f'{kind}.py').read_text()
# The captured runners set up these exact models, samples, loss and SGD arms.
setup=src[:src.index("from capture_video import Recorder")]
state={'__file__':str(here/f'{kind}.py'),'__name__':'_study'}
exec(compile(setup,'matched_robot_setup','exec'),state)
model,head,be,orig,batches,score=[state[k] for k in ['model','head','backend','orig','samples','score']]
act=kind=='act';key=state['key']
weights={'original':orig}
for arm in ['cpu','tt']:
    be.enabled=arm=='tt';head.load_state_dict(orig)
    opt=torch.optim.SGD(head.parameters(),lr=1.e-4)
    for i in range(2):
        opt.zero_grad();score(i).backward();opt.step()
    weights[arm]={k:t.detach().clone() for k,t in head.state_dict().items()}
def errors(a,b):
    d=(a-b).abs()
    assert d.dtype==a.dtype==b.dtype==torch.float32 and d.isfinite().all()
    return {'mae':d.mean(dtype=torch.float32).item(),'max':d.max().item(),'values':d.numel(),'unequal':(a!=b).sum().item()}
def chunk(i):
    torch.manual_seed(31);model.eval();model.reset()
    sample=batches[i];b={k:sample[k] if act else sample[k][:,-1] for k in [key,'observation.state']}
    with torch.no_grad():
        # Diffusion's policy builds its observation queue on select_action.
        if act:return model.predict_action_chunk(b).detach().clone()
        first=model.select_action(b)
        rest=list(model._queues['action'])
        return torch.stack([first,*rest],1).detach().clone()
def run():
    result={'scope':'Three ALOHA or PushT demonstration windows from two episodes. Same seed and original, CPU-trained and NPU-trained checkpoints. Full returned policy chunks include frozen CPU layers; captured dense-layer input replay separately compares the exact same denoising features. Error arithmetic is torch.float32.','weights':{}}
    dest=here/'strict'/f'{kind}_fixed_chunks.json'
    for arm,sd in weights.items():
        head.load_state_dict(sd);be.enabled=False;xs=[]
        hook=head.register_forward_pre_hook(lambda layer,args:xs.append(args[0].detach().clone().reshape(-1,head.in_features)))
        cp=torch.cat([chunk(i) for i in range(3)]);hook.remove()
        be.enabled=True;npus=torch.cat([chunk(i) for i in range(3)])
        actions=errors(cp,npus);x=torch.cat(xs)
        with torch.no_grad():
            be.enabled=False;ref=head(x);be.enabled=True;candidate=torch.cat([head(v) for v in x.split(256)])
        result['weights'][arm]={'actions':actions,'projection':errors(ref,candidate),'captured_calls':len(xs),'chunk_shape':list(cp.shape)}
        dest.write_text(json.dumps(result,indent=2))
    be.close()
run()
