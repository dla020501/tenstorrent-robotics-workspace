from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,time
root=Path(__file__).parent/'demos/aloha_sim_transfer_cube_human'
revision='8f81f044cbc65d9c1efbe5a302e8f9f4c16a86ed'
base=f'https://huggingface.co/datasets/lerobot/aloha_sim_transfer_cube_human/resolve/{revision}/'
def fetch(rel):
    p=root/rel
    if p.is_file():return
    for i in range(4):
        try:
            resp=requests.get(base+rel,timeout=35);resp.raise_for_status()
            if len(resp.content)<600:raise ValueError('unexpected short response')
            tmp=p.with_suffix(p.suffix+'.part');tmp.write_bytes(resp.content);tmp.replace(p);return
        except requests.RequestException:
            if i==3:raise
            time.sleep(2)
rels=[prefix+f'episode_{i:06d}.'+suffix for i in range(50) for prefix,suffix in [('data/chunk-000/','parquet'),('videos/chunk-000/observation.images.top/','mp4')]]
with ThreadPoolExecutor(8) as pool:list(pool.map(fetch,rels))
print('50 camera videos and 50 corresponding action records present')
