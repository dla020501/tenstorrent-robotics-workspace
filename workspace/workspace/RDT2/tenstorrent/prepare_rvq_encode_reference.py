"""Pinned original FP32 RVQ encoder references; no NPU access."""
import hashlib
import json
from functools import partial
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
import torch.nn.functional as F
from safetensors.torch import load_model
from vqvae.models.multivqvae import MultiVQVAE
from vqvae.models.cnn.blocks import ConvBlock
from tenstorrent.prepare_rvq_decode_reference import record


def main():
    torch.set_num_threads(4);torch.manual_seed(20261105)
    source=Path('/data/s2/minseok/rdt2-assets/rvq')
    config=json.loads((source/'config.json').read_text())
    model=MultiVQVAE(**config).eval().requires_grad_(False)
    load_model(model,str(source/'model.safetensors'),strict=True,device='cpu')
    fixture=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)
    cases=[{'name':'real_'+s['key'],'actions':s['actions'].clone(),'raw_actions':s['actions_raw'].clone(),
            'previous_cpu_ids':s['rvq_encoded'].clone()} for s in fixture['samples']]
    cases.extend([{'name':'zero','actions':torch.zeros(1,24,20)},
        {'name':'ramp','actions':torch.linspace(-1,1,480).reshape(1,24,20)},
        {'name':'random','actions':torch.randn(1,24,20)/4}])
    decoded=torch.load('outputs/tenstorrent/rvq_decode_reference/evidence.pt',weights_only=True)
    for case in decoded['cases']:
        if case['name'] in ['native_greedy','zero','maximum']:
            cases.append({'name':'decoded_'+case['name'],'actions':case['normalized'].clone()})
    trace={}
    handles=[module.register_forward_hook(partial(record,trace,name)) for name,module in model.named_modules()
        if '.encoder.' in name and isinstance(module,(torch.nn.Conv1d,torch.nn.GroupNorm,ConvBlock))]
    margins={}
    with torch.no_grad():
        for index,case in enumerate(cases):
            ids=model.encode(case['actions']);assert ids.shape==(1,27)
            case['ids']=ids;case['decoded']=model.decode(ids)
            if 'previous_cpu_ids' in case:assert torch.equal(ids,case['previous_cpu_ids'])
            if index==0:
                for handle in handles:handle.remove()
                start=0
                for kind,count in [('pos',6),('rot',2),('grip',1)]:
                    residual=trace[kind+'_vqvae.encoder.conv_out'].reshape(3,256)
                    for book,quantizer in enumerate(getattr(model,kind+'_vqvae').vq.quantizers):
                        name=f'{kind}_vqvae.vq.quantizers.{book}'
                        projected=quantizer.in_proj(residual)
                        normalized=F.normalize(projected);weights=F.normalize(quantizer.weight)
                        distances=normalized.square().sum(1,keepdim=True)-2*(normalized@weights.T)+weights.square().sum(1)
                        chosen=distances.argmin(1)
                        assert torch.equal(chosen,ids[:,start:start+3*count].reshape(3,count)[:,book])
                        residual=residual-quantizer.decode(chosen)
                        trace[name+'.in_proj']=projected.reshape(1,1,3,32).clone()
                        trace[name+'.distances']=distances.reshape(1,1,3,1024).clone()
                        trace[name+'.residual']=residual.reshape(1,1,3,256).clone()
                        best=distances.topk(2,largest=False).values
                        margins[name]=(best[:,1]-best[:,0]).tolist()
                    start+=3*count
    output=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_encode_reference');output.mkdir(exist_ok=True)
    evidence=output/'evidence.pt'
    torch.save({'cases':cases,'trace':trace,'config':config,'scale':fixture['action_scale'],'offset':fixture['action_offset']},evidence)
    files=[Path(__file__),source/'config.json',source/'model.safetensors',*sorted(Path('vqvae/models').rglob('*.py'))]
    report={'passed':True,'scope':__doc__,'npu_access_denied':True,'npu_executions':0,
        'cases':[c['name'] for c in cases],'first_real_case_taps':len(trace),'nearest_code_margins':margins,
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files},
        'evidence_sha256':hashlib.file_digest(evidence.open('rb'),'sha256').hexdigest()}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
