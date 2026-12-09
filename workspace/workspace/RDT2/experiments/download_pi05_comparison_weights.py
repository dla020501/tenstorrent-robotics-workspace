"""Pinned author-checkpoint download for the CPU/published-NPU comparison."""
import hashlib
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def download_part(job):
    index,start,end,total,path=job
    already=path.stat().st_size if path.exists() else 0
    assert already<=end-start+1
    if already==end-start+1:return path
    start+=already
    url=('https://huggingface.co/lerobot/pi05_libero/resolve/'
         'a217bfd3b14673cf2ce597e69997ab21866438dd/model.safetensors'
         f'?download=true&comparison20261117part={index}&start={start}')
    request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(request,timeout=90) as response,path.open('ab') as stream:
        assert response.status==206 and response.headers['Content-Range']==f'bytes {start}-{end}/{total}'
        while chunk:=response.read(8*1024*1024):stream.write(chunk)
    assert path.stat().st_size==already+end-start+1
    print(json.dumps({'part_complete':index,'bytes':path.stat().st_size}),flush=True)
    return path


def main():
    root=Path('/data/s2/minseok/rdt2-assets/reference/changh95/comparison_20261117/cpu_validation')
    weights=root/'weights';prefix=weights/'model.safetensors.incomplete';target=weights/'model.safetensors'
    assert prefix.exists() and not target.exists()
    total=14467165872;done=prefix.stat().st_size;assert 0<done<total
    parts=weights/'download_parts';parts.mkdir(exist_ok=True)
    width=(total-done+7)//8;jobs=[];begin=time.monotonic()
    for index,start in enumerate(range(done,total,width)):
        jobs.append((index,start,min(start+width,total)-1,total,parts/f'part{index:02d}'))
    print(json.dumps({'prefix_reused_bytes':done,'remaining_parts':len(jobs)}),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:paths=list(pool.map(download_part,jobs))
    temporary=weights/'model.safetensors.assembled'
    with temporary.open('wb') as output:
        for path in [prefix,*paths]:
            with path.open('rb') as stream:shutil.copyfileobj(stream,output,16*1024*1024)
    assert temporary.stat().st_size==total
    sha=hashlib.file_digest(temporary.open('rb'),'sha256').hexdigest()
    assert sha=='21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4'
    temporary.rename(target)
    (root/'weights_verified.json').write_text(json.dumps({'repo':'lerobot/pi05_libero',
        'revision':'a217bfd3b14673cf2ce597e69997ab21866438dd','sha256':sha,'bytes':total,
        'parallel_download_seconds':time.monotonic()-begin,'prefix_reused_bytes':done},indent=2)+'\n')
    for path in [prefix,*paths]:path.unlink()
    parts.rmdir()
    print('14.47GB pinned checkpoint SHA256 verified',flush=True)


if __name__=='__main__':main()
