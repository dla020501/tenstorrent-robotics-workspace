import torch,torch_xla,json,math
import torch.nn.functional as F
from resident_ppo import ROOT,unflatten
torch.set_num_threads(1)
d=torch_xla.device()
torch_xla.set_custom_compile_options({'optimization_level':'0','math_fidelity':'hifi4','fp32_dest_acc_en':'true'})
b=torch.load(ROOT/'input.pt',weights_only=True)
x=b['obs'];pp=b['policy']
host=unflatten(pp['weights'],pp['shapes'])
def stats(a,h):
    v=a.detach().cpu()
    return dict(mae=(v-h).abs().mean().item(),max_abs=(v-h).abs().max().item(),finite=torch.isfinite(v).all().item(),std=v.std().item())
result={}
for layout in ('split','individual'):
    p=unflatten(pp['weights'].to(d),pp['shapes']) if layout=='split' else [t.to(d) for t in host]
    result[layout]={}
    for mode in ['builtin','primitive']:
        y=x.to(d);h=x
        stages={}
        for name,i,j in [('l1',0,1),('ln1',2,3),('l2',4,5),('ln2',6,7),('head',8,9)]:
            if name in ['l1','l2','head']:
                y=F.linear(y,p[i],p[j]);h=F.linear(h,host[i],host[j])
                if name=='l1':y=y.relu();h=h.relu()
            else:
                h=F.layer_norm(h,(64,),*host[i:j+1])
                if mode=='builtin':y=F.layer_norm(y,(64,),p[i],p[j])
                else:
                    centered=y-y.mean(-1,keepdim=True)
                    y=centered*(centered.square().mean(-1,keepdim=True)+1e-5).rsqrt()*p[i]+p[j]
            stages[name]=stats(y,h)
        result[layout][mode]=stages
        print(layout,mode,stages,flush=True)
(ROOT/'xla_stages.json').write_text(json.dumps(result,indent=2)+'\n')
