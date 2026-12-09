"""Read one full action weight+bias from each public alternative, using HTTP byte ranges."""
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import torch

CANDIDATES=[('kuromivv/DexVLA','checkpoint-60000/'),('cuichaowei/dexvla_robotwin',''),('xinyi5/dexvla-ft-50k','')]
def probe(pair):
    repo,prefix=pair
    root=f'https://huggingface.co/{repo}/'
    commit=requests.get(f'https://huggingface.co/api/models/{repo}',timeout=12).json()['sha']
    cfg=requests.get(root+'raw/'+commit+'/'+prefix+'config.json',timeout=15).json()
    idx=requests.get(root+'raw/'+commit+'/'+prefix+'model.safetensors.index.json',timeout=15).json()['weight_map']
    key='policy_head.final_layer.linear.weight'
    path=root+'resolve/'+commit+'/'+prefix+idx[key]
    def part(a,b):
        # Cache key is unique per range because the hub caches signed range redirects.
        with requests.get(path,params={'audit_range':f'{a}-{b}'},headers={'Range':f'bytes={a}-{b}'},stream=True,timeout=(6,20)) as r:
            if r.status_code!=206:
                raise RuntimeError(f'HTTP {r.status_code}, no byte-range response')
            buf=b''.join(r.iter_content(65536))
            assert len(buf)==b-a+1
            return buf
    result={'repo':repo,'url':root+'tree/'+commit+'/'+prefix,'commit':commit,'architecture':cfg.get('architectures'),'policy_head_type':cfg.get('policy_head_type'),'indexed_tensors':len(idx)}
    try:
        n=struct.unpack('<Q',part(0,7))[0]
        assert n<10000000
        header=json.loads(part(8,7+n))
        result['tensors']={}
        for k in (key,key.rsplit('.',1)[0]+'.bias'):
            m=header[k]
            a,b=m['data_offsets']
            assert b-a<2000000
            buf=part(8+n+a,8+n+b-1)
            dtype={'BF16':torch.bfloat16,'F16':torch.float16,'F32':torch.float32}[m['dtype']]
            t=torch.frombuffer(bytearray(buf),dtype=dtype).float()
            result['tensors'][k]={'shape':m['shape'],'stored_dtype':m['dtype'],'numel':t.numel(),'finite_elements':int(torch.isfinite(t).sum()),'max_abs':float(t.abs().max()),'raw_sha256':hashlib.sha256(buf).hexdigest()}
    except Exception as exc:
        result['range_error']=str(exc)
    return result
with ThreadPoolExecutor(3) as pool:
    data=list(pool.map(probe,CANDIDATES))
Path(__file__).with_name('other-dex-checkpoints.json').write_text(json.dumps(data,indent=2)+'\n')
