import requests,subprocess,concurrent.futures
from pathlib import Path
base=Path('/data/s2/minseok/vla7')
def fetch(pair):
 model,repo=pair
 root=base/'tokens'/model;root.mkdir(exist_ok=True,parents=True)
 info=requests.get('https://huggingface.co/api/models/'+repo).json()
 files=[s['rfilename'] for s in info['siblings'] if '/' not in s['rfilename'] and s['rfilename'].endswith(('.json','.model','.txt','.py','.jinja'))]
 for f in files:
  url=f'https://huggingface.co/{repo}/resolve/{info["sha"]}/{f}'; resp=requests.get(url);resp.raise_for_status();(root/f).write_bytes(resp.content)
 print(repo,files,flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as e:list(e.map(fetch,[('oft','moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10'),('adapter','VLA-Adapter/LIBERO-Object-Pro'),('groot','lerobot/eagle2hg-processor-groot-n1p5')]))
