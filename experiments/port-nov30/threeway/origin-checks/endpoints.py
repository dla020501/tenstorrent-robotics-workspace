"""Check public anonymous release URLs; read only the first error bytes for binary endpoints."""
import concurrent.futures
import datetime
import json
import requests
from pathlib import Path

links={
'kscale_weights':'https://kscale-public.s3.amazonaws.com/evla_18092024/evla_18092024.tar.gz',
'hssd_required_object':'https://huggingface.co/datasets/hssd/hssd-models/resolve/main/objects/0/012206d2b382d07af6b113f4968003c7d8d70b85.glb',
'dex_author_models':'https://huggingface.co/api/models?author=lesjie&limit=200',
'dex_hf_search':'https://huggingface.co/api/models?search=DexVLA&limit=100',
'divla_hf_search':'https://huggingface.co/api/models?search=DiVLA&limit=100',
'divla_author_home':'https://diffusion-vla.github.io/',
'dex_author_home':'https://dex-vla.github.io/',
'author_stage1_H':'https://huggingface.co/api/models/lesjie/scale_dp_h',
'author_stage1_L':'https://huggingface.co/api/models/lesjie/scale_dp_l',
'author_data':'https://huggingface.co/api/datasets/lesjie/dexvla_example_data',
}
def get(pair):
    key,url=pair
    try:
        with requests.get(url,stream=True,timeout=(7,15)) as response:
            data={'status':response.status_code,'url':url}
            if 'api/' in url:
                j=response.json()
                data['ids']=[i.get('id') for i in j] if isinstance(j,list) else [j.get('id')]
                if isinstance(j,dict):
                    data['files']=[i.get('rfilename') for i in j.get('siblings',[])]
            elif response.status_code>=400:
                data['detail']=next(response.iter_content(512),b'').decode(errors='replace').split('<RequestId>')[0][:400]
            return key,data
    except Exception as exc:
        return key,{'url':url,'exception':str(exc)}
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    results=dict(pool.map(get,links.items()))
Path(__file__).with_name('availability.json').write_text(json.dumps({'anonymous_get_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'endpoints':results},indent=2)+'\n')
