"""Time one complete 10-step policy prediction on the same image/noise and complete updated expert checkpoint."""
from pathlib import Path
src=Path(__file__).with_name('smol_full_expert.py')
exec(compile(src.read_text().split('def flat(')[0],str(src),'exec'))
import sys
mode=sys.argv[1]
weights=torch.load(root/'generated'/f'smol_full_expert_{mode}.pt',weights_only=True)
with torch.no_grad():
    for name,v in model.named_parameters():
        if v.requires_grad:v.copy_(weights[name])
model.eval();result={'train':mode,'steps':model.config.num_steps,'linear_layers':len(changed),'scope':'One entire original denoising trajectory on a real held-out LIBERO sample. All 117 trained expert and input/output projections use SFPU; frozen VLM and other operations stay on host.'}
ys={}
for ev in ['cpu','tt']:
    backend.enabled=ev=='tt'
    start=time.monotonic();ys[ev]=predict(sample[2],noise(42)).clone().float()
    result[ev+'_seconds']=time.monotonic()-start
    print(ev,result[ev+'_seconds'],dict(backend.counts),flush=True)
e=(ys['cpu']-ys['tt']).abs()
result.update(components=int(e.numel()),mae=float(e.mean(dtype=torch.float32)),max=float(e.max()),finite=bool(e.isfinite().all()),counts=dict(backend.counts))
np.savez_compressed(root/'generated'/f'smol_fast_fixed_{mode}.npz',cpu=ys['cpu'].numpy(),npu=ys['tt'].numpy())
(root/'results'/f'smol_fast_fixed_{mode}.json').write_text(json.dumps(result,indent=2)+'\n')
gold=np.load(root/'generated'/f'smol_full_fixed_{mode}.npz')
assert np.array_equal(ys['tt'].numpy(),gold['npu']),float(np.abs(ys['tt'].numpy()-gold['npu']).max())
assert np.array_equal(ys['cpu'].numpy(),gold['cpu'])
result['identical_to_original_npu']=True
(root/'results'/f'smol_fast_fixed_{mode}.json').write_text(json.dumps(result,indent=2)+'\n')
backend.close()
