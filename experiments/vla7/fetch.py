from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests,subprocess
root=Path(__file__).parent
names=['vrfai/pi0-libero-finetuned-v044-gguf','vrfai/openvla-oft-libero-gguf','vrfai/vla-adapter-libero-gguf','vrfai/gr00tn1d5-libero-object-gguf','FYX026/MergeVLA-LIBERO','openvla/openvla-7b-finetuned-libero-spatial']
def fetch(repo):
 j=requests.get('https://huggingface.co/api/models/'+repo).json(); sha=j['sha']
 for e in j['siblings']:
  f=e['rfilename']
  if repo.startswith('vrfai/') and not f.endswith(('.gguf','.json','.md')):continue
  if 'MergeVLA' in repo and not f.startswith('Spatial/'):continue
  if 'lora_adapter/' in f: continue
  p=root/'downloads'/repo.split('/')[1]/f;p.parent.mkdir(exist_ok=True,parents=True)
  if not p.exists():
   subprocess.run(['curl','--fail','-sSL','--retry','4','-o',str(p)+'.partial','https://huggingface.co/'+repo+'/resolve/'+sha+'/'+f],check=True)
   Path(str(p)+'.partial').rename(p)
  print(repo,sha,f,p.stat().st_size,flush=True)
with ThreadPoolExecutor(6) as pool:list(pool.map(fetch,names))
