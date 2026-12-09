"""Hold weights, actual image, seeded denoising loop and residual fixed. Vary only contraction implementation."""
from pathlib import Path
p=Path(__file__).with_name('residual_policy.py')
s=p.read_text().split('frozen_action=action')[0].replace('port=14600+','port=14800+').replace("stem=f'{arch}-{ts}'","stem=f'{arch}-loop-{ts}'")
exec(compile(s,str(p),'exec'))
frozen=action
class CPUVector:
    def mm(self,x,w):
        def tree(t):
            if t.shape[1]==1:return t[:,0]
            n=1<<(t.shape[1].bit_length()-1)
            if n!=t.shape[1]:return tree(t[:,:n])+tree(t[:,n:])
            y=t.reshape(t.shape[0],n//2,2,t.shape[2])
            return tree(y[:,:,0]+y[:,:,1])
        return tree(x.unsqueeze(-1)*w.unsqueeze(0))
tree=CPUVector()
device=TTBackend()
results={}
def comp(a,b):
    err=np.abs(a[:,:6].astype('float32')-b[:,:6].astype('float32'))
    return dict(mae=float(err.mean(dtype=np.float32)),max=float(err.max()),equal_elements=int((err==0).sum()),total=err.size)
try:
    for ck in ['released','cpu','tt']:
        weights=None if ck=='released' else torch.load(root/'generated'/f'{arch}_{ck}.pt',weights_only=True)
        predictions={}
        for mode in ['cpu_native','cpu_tree','npu_tree']:
            p.backend='cpu' if mode=='cpu_native' else 'tt'
            p.device=tree if mode=='cpu_tree' else device
            client._episode=1;client._step=2
            a=frozen(*samples[2][:4])
            if weights is not None:
                x=p.last_features.reshape(-1,p.last_features.shape[-1]).mean(0,keepdim=True)
                x=x/x.square().mean().add(1e-6).sqrt();w=weights['weight'];b=weights['bias']
                y=torch.nn.functional.linear(x,w,b) if mode=='cpu_native' else p.device.mm(x,w.T.contiguous())+b
                a[:,:6]=np.clip(a[:,:6]+y.reshape(horizon,6).numpy(),-1,1)
            predictions[mode]=a
        d=predictions
        results[ck]=dict(cpu_native_vs_npu_tree=comp(d['cpu_native'],d['npu_tree']),cpu_tree_vs_npu_tree=comp(d['cpu_tree'],d['npu_tree']),cpu_native_vs_cpu_tree=comp(d['cpu_native'],d['cpu_tree']))
    (root/'results'/f'{arch}_loop_parity.json').write_text(json.dumps(results,indent=2)+'\n')
finally:device.close();srv.terminate();srv.wait()
