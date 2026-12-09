"""Validate every movie and bundle exactly the data from the 18 fresh PhysX runs."""
import hashlib
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile,ZIP_DEFLATED
from score import score

root=Path(__file__).resolve().parent

def check(directory):
    result=json.loads((directory/'result.json').read_text())
    movie=directory/'evaluation.mp4'
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,width,height,nb_frames,r_frame_rate','-of','json',str(movie)],capture_output=True,text=True,check=True)
    stream=json.loads(probe.stdout)['streams'][0]
    subprocess.run(['ffmpeg','-v','error','-threads','1','-i',str(movie),'-f','null','-'],check=True)
    assert stream['codec_name']=='h264' and int(stream['nb_frames'])==result['video_frames']==140 and stream['r_frame_rate']=='10/1'
    return {'episode':str(directory.relative_to(root)),**stream,'bytes':movie.stat().st_size,'sha256':hashlib.sha256(movie.read_bytes()).hexdigest(),
            'source_state_sha256':hashlib.sha256((directory/'state.npz').read_bytes()).hexdigest(),'all_frames_decoded':True}

def main():
    dirs=sorted(r.parent for r in (root/'rollouts').glob('*/*/result.json'))
    assert len(dirs)==18
    with ThreadPoolExecutor(max_workers=4) as pool:videos=list(pool.map(check,dirs))
    (root/'verified-videos.json').write_text(json.dumps(videos,indent=2))
    subprocess.run([__import__('sys').executable,str(root/'score.py'),str(root)],check=True)
    index=json.loads((root/'episode-manifest.json').read_text());assert len(index['episodes'])==len(videos)
    for seed in [42100,42101,42102]:
        assert len({r['initial_actor_sha256'] for r in index['episodes'] if r['seed']==seed})==1
    paths=[root/p for p in ['sources.json','episode-manifest.json','verified-videos.json','training-comparison.json','replay.json','divergence.json','original-preflight.json','original-launch.log','original-launch-with-gym.log','historical-500-rescore.json','REPRODUCE.txt']]
    for name in ['matched-cpu','forge-matched-cpu','matched-tt-xla-scratch','online-cpu','forge-cpu','online-tt-xla']:
        for p in (root/name).glob('*'):
            if p.is_file() and p.suffix in ['.json','.jsonl','.pt']:
                paths.append(p)
    for d in dirs:
        paths.extend(d/f for f in ['result.json','measurements.json','randomization.json','state.npz','policy_io.npz','trace.json'])
    for p in (root/'forge-rollouts').glob('*/*/result.json'):paths.append(p)
    for p in (root/'repeatability').glob('*/*/result.json'):paths.append(p)
    with ZipFile(root/'decplm-raw.zip','w',compression=ZIP_DEFLATED,compresslevel=5) as z:
        for p in paths:z.write(p,str(p.relative_to(root)))
    with ZipFile(root/'decplm-raw.zip') as z:assert z.testzip() is None
    print(len(paths),'raw entries',len(videos),'videos verified')


if __name__=='__main__':
    main()
