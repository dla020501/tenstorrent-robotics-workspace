"""Original FP32 RVQ decoder references on real, generated and boundary IDs."""
import hashlib
import json
from functools import partial
from pathlib import Path
from tenstorrent.offline_devices import deny_npu_access

deny_npu_access()

import torch
from safetensors.torch import load_model
from models.normalizer.normalizer import LinearNormalizer
from vqvae.models.multivqvae import MultiVQVAE
from vqvae.models.cnn.blocks import ConvBlock


def record(trace,name,module,inputs,output):
    trace[name]=output.detach().transpose(1,2).reshape(1,1,output.shape[2],output.shape[1]).contiguous().clone()


def main():
    torch.set_num_threads(4)
    source=Path('/data/s2/minseok/rdt2-assets/rvq')
    config=json.loads((source/'config.json').read_text())
    model=MultiVQVAE(**config).eval().requires_grad_(False)
    load_model(model,str(source/'model.safetensors'),strict=True,device='cpu')
    fixture=torch.load('outputs/tenstorrent/real_fixture/evidence.pt',weights_only=True)
    with torch.serialization.safe_globals([torch.nn.ParameterDict]):
        params=torch.load(source/'umi_normalizer_wo_downsample_indentity_rot.pt',weights_only=True,map_location='cpu')
    normalizer=LinearNormalizer();normalizer.params_dict=params;normalizer.requires_grad_(False)
    assert torch.equal(params['action']['scale'],fixture['action_scale']) and torch.equal(params['action']['offset'],fixture['action_offset'])
    cases=[]
    for sample in fixture['samples']:
        for name,field in [('dataset','dataset_tokens'),('reencoded','rvq_encoded')]:
            cases.append({'name':name+'_'+sample['key'],'ids':sample[field].clone()})
    for name,path in [('native','qwen_decode_device/evidence.pt'),('cpu','vq_greedy_reference/evidence.pt')]:
        item=torch.load(Path('/data/s2/minseok/rdt2-assets/evidence')/path,weights_only=True)
        language_ids=torch.tensor(item['native_ids']).reshape(1,27) if name=='native' else item['ids']
        ids=(151643-(language_ids+1)).clamp(0,1023)
        cases.append({'name':name+'_greedy','ids':ids,'language_ids':language_ids})
    for name,ids in [('zero',torch.zeros(1,27,dtype=torch.int64)),('maximum',torch.full((1,27),1023)),
                     ('alternating',(torch.arange(27)%2*1023).reshape(1,27))]:
        cases.append({'name':name,'ids':ids})
    language_ids=torch.tensor([0,151643,151644,150618,151642]*6)[:27].reshape(1,27)
    cases.append({'name':'language_id_clamp','ids':(151643-(language_ids+1)).clamp(0,1023),'language_ids':language_ids})
    trace={}
    handles=[module.register_forward_hook(partial(record,trace,name)) for name,module in model.named_modules()
        if '.decoder.' in name and isinstance(module,(torch.nn.Conv1d,torch.nn.ConvTranspose1d,torch.nn.GroupNorm,ConvBlock))]
    with torch.no_grad():
        for index,case in enumerate(cases):
            ids=case['ids'].long();assert ids.shape==(1,27) and bool(((0<=ids)&(ids<1024)).all())
            case['normalized']=model.decode(ids)
            case['actions']=normalizer['action'].unnormalize(case['normalized'])
            case.setdefault('language_ids',151642-ids)
            assert bool(torch.isfinite(case['actions']).all())
            if index==0:
                for handle in handles:handle.remove()
                start=0
                for kind,count in [('pos',6),('rot',2),('grip',1)]:
                    component=getattr(model,kind+'_vqvae')
                    trace[kind+'_vqvae.vq']=component.vq.decode(ids[:,start:start+3*count].reshape(3,count)).reshape(1,1,3,256)
                    start+=3*count
    output=Path('/data/s2/minseok/rdt2-assets/evidence/rvq_decode_reference');output.mkdir(exist_ok=True)
    evidence=output/'evidence.pt'
    torch.save({'cases':cases,'trace':trace,'config':config,'scale':fixture['action_scale'],'offset':fixture['action_offset']},evidence)
    files=[Path(__file__),source/'config.json',source/'model.safetensors',source/'umi_normalizer_wo_downsample_indentity_rot.pt',
           *sorted(Path('vqvae/models').rglob('*.py')),Path('models/normalizer/normalizer.py')]
    report={'passed':True,'scope':__doc__,'npu_executions':0,'npu_access_denied':True,'cases':[c['name'] for c in cases],
        'first_case_taps':len(trace),'parameters':sum(p.numel() for p in model.parameters()),
        'source_sha256':{str(p):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files},
        'evidence_sha256':hashlib.file_digest(evidence.open('rb'),'sha256').hexdigest()}
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
