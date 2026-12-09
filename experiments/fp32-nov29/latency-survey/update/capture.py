from pathlib import Path
import hashlib,json,sys,torch
folder=Path(__file__).resolve().parent
source=Path('/data/s2/minseok/fp32-nov29/tasks/act.py')
sys.argv=[str(source),'act','all']
code=source.read_text()
ns={'__file__':str(source)}
exec(compile(code[:code.index("res={'trainable_parameters'")],str(source),'exec'),ns)
head,model=ns['head'],ns['model']
ns['backend'].enabled=False
capture={}
def readout(layer,args):
    capture['hidden']=args[0].detach().clone()
handle=head.register_forward_pre_hook(readout)
loss=ns['score'](0);loss.backward()
handle.remove()
b=ns['samples'][0]
target=model.normalize_targets(dict(b))['action'].detach()
x=capture['hidden']
w=head.weight.detach().clone();bias=head.bias.detach().clone()
y=torch.nn.functional.linear(x,w,bias)
l1=(torch.nn.functional.l1_loss(target,y,reduction='none')*~b['action_is_pad'].unsqueeze(-1)).mean()
# This frozen-backbone KL term is constant w.r.t. the action head; preserve its FP32 value in the measured scalar.
klconst=(loss.detach()-l1.detach()).clone()
outputs=dict(hidden=x[0],target=target[0],mask=b['action_is_pad'][0],w=w,b=bias,kl_const=klconst,full_cpu_loss=loss.detach().clone(),full_cpu_l1=l1.detach().clone(),full_cpu_dw=head.weight.grad.clone(),full_cpu_db=head.bias.grad.clone())
torch.save(outputs,folder/'act-head-fixture.pt')
hashf=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
prov={'source':str(source),'source_sha256':hashf(source),'dataset':'lerobot/aloha_sim_transfer_cube_human','episode':0,'timestep':20,'action_horizon':100,'noise_seed':101,'checkpoint':'lerobot/act_aloha_sim_transfer_cube_human','checkpoint_sha256':hashf(ns['checkpoint']/'model.safetensors'),'fixture_sha256':hashf(folder/'act-head-fixture.pt'),'loss':float(loss),'l1':float(l1),'kl_constant':float(klconst),'shapes':{k:list(v.shape) for k,v in outputs.items()},'pins':{'original_lab_code':'https://blackhole-fp32-evidence.dla6415.chatgpt.site/source/tasks/act.py','original_lab_vector_kernel':'https://blackhole-fp32-evidence.dla6415.chatgpt.site/source/tasks/worker.py'}}
(folder/'provenance.json').write_text(json.dumps(prov,indent=2))
print(prov)
