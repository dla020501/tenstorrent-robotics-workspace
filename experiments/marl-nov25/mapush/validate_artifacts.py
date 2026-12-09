"""Decode all published videos, check terminal-inclusive frame counts, dimensions, links, raw trace hashes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import json,hashlib,subprocess
import numpy as np
root=Path(__file__).resolve().parent

def check(row):
    p=root/row['video']
    src=root/row['trajectory']
    assert p.is_file() and src.is_file(),p
    with np.load(src) as z:
        states=z['root'] if 'root' in z.files else z['qpos']
        n=len(states)
    expected=len(set([*range(0,n,5),n-1]))
    result=subprocess.run(['ffprobe','-threads','1','-v','error','-select_streams','v:0','-count_frames','-show_entries',
                           'stream=codec_name,width,height,nb_read_frames','-of','json',str(p)],capture_output=True,check=True,text=True)
    s=json.loads(result.stdout)['streams'][0]
    assert s['codec_name']=='h264' and s['width']==512 and s['height']==360 and int(s['nb_read_frames'])==expected,(p,s,expected)
    rh=hashlib.sha256(src.read_bytes()).hexdigest()
    if 'trajectory_sha256' in row:assert row['trajectory_sha256']==rh
    return dict(video=row['video'],sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,frames=expected,width=512,height=360,codec='h264',trajectory_sha256=rh)

if __name__=='__main__':
    rows=json.loads((root/'manifest.json').read_text())['episodes']
    assert len(rows)==196 and len({row['video'] for row in rows})==196
    with ThreadPoolExecutor(max_workers=6) as pool:checks=list(pool.map(check,rows))
    (root/'video_validation.json').write_text(json.dumps(dict(videos=len(checks),total_frames=sum(v['frames'] for v in checks),files=checks),indent=2))
