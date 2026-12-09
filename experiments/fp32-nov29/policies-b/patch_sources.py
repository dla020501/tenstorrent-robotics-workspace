from pathlib import Path
from textwrap import dedent
p=Path('worker.py');s=p.read_text()
i=s.index('    n=1<<');j=s.index('def main():')
s=s[:i]+"""    def tree(z):
        if z.shape[1]==1:
            return z[:,0]
        n=1<<(z.shape[1].bit_length()-1)
        if n<z.shape[1]:
            return tree(z[:,:n])+tree(z[:,n:])
        v=z.reshape(z.shape[0],z.shape[1]//2,2,z.shape[2])
        return tree(v[:,:,0]+v[:,:,1])
    return tree(a.unsqueeze(-1)*b.unsqueeze(0))

"""+s[j:];s=s.replace("('stablehlo.dot','bf16'","('stablehlo.reduce','stablehlo.dot','bf16'");p.write_text(s)
p=Path('residual_policy.py');s=p.read_text().replace('from tt_smolvla.tt_backend import TTBackend,TTLinear','from vector_backend import TTBackend,TTLinear').replace("out=Path('/data/s2/minseok/vla-web-replays/libero/results')","out=root/'results'").replace('port=6000+','port=14600+')
s=s.replace("d=before['cpu']-before['tt'];", """for train,state in weights.items():
    torch.save(state,root/'generated'/f'{arch}_{train}.pt')
res['same_checkpoint_actions']={}
for tr,state in weights.items():
    head.load_state_dict(state)
    pred={}
    for mode in ['cpu','tt']:
        be.enabled=mode=='tt';p.backend=mode;client._episode=1;client._step=2
        pred[mode]=action(*samples[2][:4]).astype('float32')
    err=np.abs(pred['cpu']-pred['tt'])
    res['same_checkpoint_actions'][tr]={'mae6':float(err[:,:6].mean(dtype=np.float32)),'max6':float(err[:,:6].max())}
d=before['cpu']-before['tt'];""")
p.write_text(s)
for name in ['dream_save.py','dream_retrained.py']:
    p=Path(name);s=p.read_text().replace('from tt_smolvla.tt_backend import TTBackend,TTLinear','from vector_backend import TTBackend,TTLinear').replace("Path('/workspace/workspace/outputs/vla7')","(root/'results')").replace("Path('/workspace/workspace/outputs/vla7/dream_train_replay.json')","(root/'results/dream_train_replay.json')")
    if name=='dream_save.py':
        s=s.replace('handle.remove()',"""res['same_checkpoint_actions']={}
for tr,weights in states.items():
    head.load_state_dict(weights);vals={}
    for mode in ['cpu','tt']:
        history.clear();step=0;conditions.clear();be.enabled=mode=='tt'
        vals[mode]=estimate(*obs[2]).astype('float32')
    err=np.abs(vals['cpu']-vals['tt'])
    res['same_checkpoint_actions'][tr]=dict(mae6=float(err[:,:6].mean(dtype=np.float32)),max6=float(err[:,:6].max()))
handle.remove()""")
    p.write_text(s)
p=Path('smol_matched.py');s=p.read_text().replace('from tt_smolvla.tt_backend import install_ttnn,TTBackend','from vector_backend import TTLinear,TTBackend').replace('backend=TTBackend(device_ids=[0]);install_ttnn(model,backend)','model.requires_grad_(False)\nbackend=TTBackend(device_ids=[0]);head=TTLinear(model.model.action_out_proj,backend);model.model.action_out_proj=head;head.requires_grad_(True)').replace("fp=out/'vla7/smol_matched.json'","fp=root/'results/smol_matched.json'").replace('full unfrozen action expert','only original action_out_proj updated, all remaining original LeRobot layers frozen on CPU').replace("res.update(pretrained_mae", """res['same_checkpoint_actions']={}
for tr,state in params.items():
    restore(state)
    torch.save(head.state_dict(),root/'generated'/f'smol_{tr}.pt')
    backend.enabled=False;a=predict(sample[2],noise(42)).float()
    backend.enabled=True;b=predict(sample[2],noise(42)).float()
    err=(a-b).abs();res['same_checkpoint_actions'][tr]=dict(mae=float(err.mean()),max=float(err.max()))
res.update(pretrained_mae""")
p.write_text(s)
